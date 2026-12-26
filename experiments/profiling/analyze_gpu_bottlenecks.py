import csv
import shutil
import statistics
import subprocess
import threading
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from src.models.resnet import get_model

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
BATCH_SIZES = (1, 8, 16, 32)
MAX_BATCH_SIZE = max(BATCH_SIZES)
INPUT_SHAPE = (MAX_BATCH_SIZE, 3, 224, 224)
SEED = 42
WARMUP_ITERATIONS = 30
LATENCY_ITERATIONS = 300
PROFILE_ITERATIONS = 5
GPU_SAMPLE_INTERVAL_MS = 100
TOP_KERNELS = 15

BATCH_RESULTS_CSV = Path("results/gpu_bottleneck_batch_metrics.csv")
KERNEL_RESULTS_CSV = Path("results/gpu_bottleneck_kernel_metrics.csv")
LATENCY_RESULTS_CSV = Path("results/gpu_bottleneck_latency_samples.csv")
REPORT_PATH = Path("results/gpu_bottleneck_report.md")


def _probe_ncu_counters():
    ncu_path = shutil.which("ncu")
    if not ncu_path:
        return {"status": "unavailable", "detail": "ncu executable not found"}

    try:
        result = subprocess.run(
            [ncu_path, "--query-metrics", "--devices", "0"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "detail": "ncu metric query timed out"}

    output = f"{result.stdout}\n{result.stderr}"
    if "ERR_NVGPUCTRPERM" in output:
        return {
            "status": "permission_denied",
            "detail": "Nsight Compute returned ERR_NVGPUCTRPERM",
        }
    if result.returncode == 0:
        return {
            "status": "query_succeeded",
            "detail": "metric query succeeded; this script does not collect Nsight counters",
        }
    return {
        "status": "unavailable",
        "detail": output.strip().splitlines()[-1] if output.strip() else "metric query failed",
    }


def _start_gpu_sampler():
    if not shutil.which("nvidia-smi"):
        return None
    process = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
            f"--loop-ms={GPU_SAMPLE_INTERVAL_MS}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    samples = []

    def collect():
        for line in process.stdout:
            try:
                gpu_pct, memory_pct = (int(value.strip()) for value in line.split(","))
            except ValueError:
                continue
            samples.append((gpu_pct, memory_pct))

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    return process, thread, samples


def _stop_gpu_sampler(sampler):
    if sampler is None:
        return []
    process, thread, samples = sampler
    process.terminate()
    process.wait()
    thread.join()
    return samples


def _benchmark_latency(model, all_inputs, batch_size):
    inputs = all_inputs[:batch_size]

    def forward():
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            model(inputs)

    for _ in range(WARMUP_ITERATIONS):
        forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    sampler = _start_gpu_sampler()
    event_pairs = []
    for _ in range(LATENCY_ITERATIONS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        forward()
        end.record()
        event_pairs.append((start, end))
    torch.cuda.synchronize()
    utilization_samples = _stop_gpu_sampler(sampler)

    latencies_ms = [start.elapsed_time(end) for start, end in event_pairs]
    average_latency_ms = statistics.mean(latencies_ms)
    gpu_util = [sample[0] for sample in utilization_samples]
    memory_util = [sample[1] for sample in utilization_samples]
    return {
        "latency_mean_ms": average_latency_ms,
        "latency_median_ms": statistics.median(latencies_ms),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "latency_std_ms": statistics.stdev(latencies_ms),
        "throughput_images_per_sec": batch_size * 1000 / average_latency_ms,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "gpu_util_avg_pct": statistics.mean(gpu_util) if gpu_util else None,
        "gpu_util_max_pct": max(gpu_util) if gpu_util else None,
        "memory_util_avg_pct": statistics.mean(memory_util) if memory_util else None,
        "utilization_sample_count": len(utilization_samples),
        "latencies_ms": latencies_ms,
    }


def _profile_batch(model, all_inputs, batch_size):
    inputs = all_inputs[:batch_size]

    def forward():
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            model(inputs)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_flops=True,
    ) as profiler:
        for _ in range(PROFILE_ITERATIONS):
            forward()
    torch.cuda.synchronize()

    averages = profiler.key_averages()
    launch_events = [
        event for event in averages
        if event.key.lower().startswith(("cudalaunch", "culaunch"))
    ]
    launch_api_time_ms = sum(
        event.self_cpu_time_total for event in launch_events
    ) / 1000
    cpu_self_time_ms = sum(
        event.self_cpu_time_total for event in averages
        if not event.key.lower().startswith(("cudalaunch", "culaunch"))
    ) / 1000

    kernels = {}
    for event in profiler.events():
        if getattr(event, "activity_type", "") != "kernel":
            continue
        name = event.name
        if name not in kernels:
            kernels[name] = {"time_us": 0.0, "count": 0}
        kernels[name]["time_us"] += float(event.device_time_total or 0.0)
        kernels[name]["count"] += 1

    kernel_time_ms = sum(kernel["time_us"] for kernel in kernels.values()) / 1000
    convolution_flops = sum(
        float(getattr(event, "flops", 0) or 0)
        for event in profiler.key_averages(group_by_input_shape=True)
        if event.key == "aten::cudnn_convolution"
    )
    convolution_flops = convolution_flops or None
    ranked_kernels = sorted(
        kernels.items(),
        key=lambda item: item[1]["time_us"],
        reverse=True,
    )
    return {
        "profiled_iterations": PROFILE_ITERATIONS,
        "cpu_self_time_ms_total": cpu_self_time_ms,
        "cpu_self_time_ms_per_inference": cpu_self_time_ms / PROFILE_ITERATIONS,
        "cpu_launch_api_time_ms_total": launch_api_time_ms,
        "cpu_launch_api_time_ms_per_inference": launch_api_time_ms / PROFILE_ITERATIONS,
        "cpu_launch_api_call_count": sum(event.count for event in launch_events),
        "cpu_launch_api_calls_per_inference": (
            sum(event.count for event in launch_events) / PROFILE_ITERATIONS
        ),
        "cuda_kernel_time_ms_total": kernel_time_ms,
        "cuda_kernel_time_ms_per_inference": kernel_time_ms / PROFILE_ITERATIONS,
        "cuda_kernel_count": sum(kernel["count"] for kernel in kernels.values()),
        "cuda_kernel_count_per_inference": (
            sum(kernel["count"] for kernel in kernels.values()) / PROFILE_ITERATIONS
        ),
        "cpu_launch_to_kernel_time_ratio": (
            launch_api_time_ms / kernel_time_ms if kernel_time_ms else None
        ),
        "profiler_estimated_convolution_flops_total": convolution_flops,
        "profiler_estimated_convolution_tflops": (
            convolution_flops / (kernel_time_ms / 1000) / 1e12
            if kernel_time_ms and convolution_flops else None
        ),
        "kernels": ranked_kernels,
    }


def _classify_workload(rows, counter_status):
    batch_1 = next(row for row in rows if row["batch_size"] == 1)
    batch_16 = next(row for row in rows if row["batch_size"] == 16)
    batch_32 = next(row for row in rows if row["batch_size"] == 32)
    launch_ratio = batch_32["cpu_launch_to_kernel_time_ratio"]
    throughput_growth = (
        batch_32["throughput_images_per_sec"]
        / batch_16["throughput_images_per_sec"]
    )

    if (
        batch_32["gpu_util_avg_pct"] is not None
        and batch_32["gpu_util_avg_pct"] >= 80
        and throughput_growth < 1.2
        and launch_ratio is not None
        and launch_ratio < 0.2
    ):
        classification = "primarily compute/SM-saturation-limited (provisional)"
        evidence = (
            f"At batch 32, sampled GPU utilization was "
            f"{batch_32['gpu_util_avg_pct']:.1f}%; throughput increased only "
            f"{throughput_growth:.2f}x from batch 16 to 32; host launch API time "
            f"was {launch_ratio:.1%} of summed kernel time."
        )
    elif (
        batch_1["gpu_util_avg_pct"] is not None
        and batch_1["gpu_util_avg_pct"] < 70
        and batch_1["cpu_launch_to_kernel_time_ratio"] is not None
        and batch_1["cpu_launch_to_kernel_time_ratio"] >= 0.2
    ):
        classification = "launch/underfilled at small batches; mixed at larger batches"
        evidence = (
            f"Batch 1 sampled GPU utilization was {batch_1['gpu_util_avg_pct']:.1f}% "
            f"with host-launch/kernel ratio "
            f"{batch_1['cpu_launch_to_kernel_time_ratio']:.1%}; throughput scaling "
            f"to batch 32 was "
            f"{batch_32['throughput_images_per_sec'] / batch_1['throughput_images_per_sec']:.2f}x."
        )
    else:
        classification = "mixed / not definitively classified"
        evidence = (
            f"Batch-32 utilization={batch_32['gpu_util_avg_pct']}; "
            f"batch-16-to-32 throughput growth={throughput_growth:.2f}x; "
            f"batch-32 launch/kernel ratio={launch_ratio}."
        )

    if counter_status["status"] != "query_succeeded":
        evidence += (
            " Nsight hardware counters are unavailable, so physical SM activity, "
            "occupancy, and DRAM bandwidth cannot be used to distinguish compute- "
            "from memory-bound execution conclusively."
        )
    return classification, evidence


def _write_report(rows, kernel_rows, counter_status, device_properties):
    classification, evidence = _classify_workload(rows, counter_status)
    table = [
        "| Batch | Mean latency (ms) | P95 (ms) | Images/s | GPU util avg/max "
        "(samples) | Memory util avg | Peak allocated (MiB) | Peak reserved (MiB) | "
        "Kernel ms/inference | Launch ms/inference |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        gpu_util = (
            f"{row['gpu_util_avg_pct']:.1f}/{row['gpu_util_max_pct']}% "
            f"({row['utilization_sample_count']})"
            if row["gpu_util_avg_pct"] is not None else "n/a"
        )
        memory_util = (
            f"{row['memory_util_avg_pct']:.1f}%"
            if row["memory_util_avg_pct"] is not None else "n/a"
        )
        table.append(
            f"| {row['batch_size']} | {row['latency_mean_ms']:.3f} | "
            f"{row['latency_p95_ms']:.3f} | "
            f"{row['throughput_images_per_sec']:.1f} | {gpu_util} | "
            f"{memory_util} | {row['peak_allocated_mib']:.1f} | "
            f"{row['peak_reserved_mib']:.1f} | "
            f"{row['cuda_kernel_time_ms_per_inference']:.3f} | "
            f"{row['cpu_launch_api_time_ms_per_inference']:.3f} |"
        )

    top_kernel_lines = []
    for batch_size in BATCH_SIZES:
        selected = [row for row in kernel_rows if row["batch_size"] == batch_size]
        top_kernel_lines.append(f"### Batch {batch_size}")
        top_kernel_lines.extend(
            f"- {row['kernel_time_ms']:.3f} ms total, {row['call_count']} calls: "
            f"`{row['kernel_name']}`"
            for row in selected[:5]
        )

    dram_status = (
        f"Nsight query status: {counter_status['status']} "
        f"({counter_status['detail']})."
    )
    lines = [
        "# Compiled ResNet-50 GPU Bottleneck Analysis",
        "",
        f"- GPU: {device_properties.name}; compute capability "
        f"{device_properties.major}.{device_properties.minor}; "
        f"{device_properties.multi_processor_count} SMs",
        f"- PyTorch {torch.__version__}; checkpoint `{CHECKPOINT_PATH}`",
        "- Compiled inference, FP16 autocast, channels-last; batch sizes 1, 8, 16, 32",
        f"- Warmup: {WARMUP_ITERATIONS}; latency samples: {LATENCY_ITERATIONS} "
        "CUDA-event forwards per batch; profiler window: "
        f"{PROFILE_ITERATIONS} forwards per batch",
        "",
        "## Scaling, utilization, and memory",
        "",
        *table,
        "",
        "GPU utilization and memory utilization are sampled by nvidia-smi over the "
        "whole device; other processes can affect these values. Memory utilization "
        "is an activity percentage, not a byte/s measurement. PyTorch allocated and "
        "reserved memory are allocator peaks during the latency phase.",
        "",
        "## CPU, kernels, and bandwidth",
        "",
        "CUDA kernel time/count and CPU launch API time/count come from PyTorch Profiler. "
        "CPU launch and GPU execution overlap; do not add them as wall time. "
        "Convolution FLOPs are profiler estimates, not hardware-counter measurements.",
        f"{dram_status}",
        "SM occupancy, active warps, and physical DRAM throughput/bandwidth are "
        "reported as unavailable unless hardware-counter permissions are granted. "
        "No bandwidth estimate is substituted for a measurement.",
        "",
        "## Top kernels",
        "",
        *top_kernel_lines,
        "",
        "## Classification",
        "",
        f"**{classification}**",
        "",
        evidence,
        "",
        "This is evidence-based but provisional without SM/DRAM counters. Use the "
        "kernel CSV for per-kernel times by batch size and the batch CSV for all "
        "measured and estimated fields.",
        "",
        "## Reproduction",
        "",
        "Run `python -m experiments.profiling.analyze_gpu_bottlenecks`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU bottleneck analysis requires CUDA.")

    counter_status = _probe_ncu_counters()
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)

    generator = torch.Generator().manual_seed(SEED)
    all_inputs = torch.randn(
        INPUT_SHAPE,
        generator=generator,
        dtype=torch.float32,
    ).to(DEVICE).contiguous(memory_format=torch.channels_last)

    torch.backends.cudnn.benchmark = False
    torch._dynamo.reset()
    model = torch.compile(model)
    device_properties = torch.cuda.get_device_properties(0)
    batch_rows = []
    kernel_rows = []
    latency_rows = []

    print(
        f"Compiled ResNet-50 | {torch.cuda.get_device_name()} | "
        f"FP16 autocast/channels-last | batches={BATCH_SIZES}"
    )
    print(f"Nsight counters: {counter_status['status']} ({counter_status['detail']})")

    for batch_size in BATCH_SIZES:
        print(f"\nBatch size {batch_size}: compile/warmup, latency, profile")
        latency_metrics = _benchmark_latency(model, all_inputs, batch_size)
        profiler_metrics = _profile_batch(model, all_inputs, batch_size)
        kernel_events = profiler_metrics.pop("kernels")

        row = {
            "batch_size": batch_size,
            "execution": "torch.compile",
            "precision": "FP16 autocast",
            "memory_format": "channels_last",
            "cudnn_benchmark": False,
            "warmup_iterations": WARMUP_ITERATIONS,
            "latency_iterations": LATENCY_ITERATIONS,
            "cuda_device": device_properties.name,
            "torch_version": torch.__version__,
            "ncu_counter_status": counter_status["status"],
            "ncu_counter_detail": counter_status["detail"],
            "sm_occupancy_pct": None,
            "dram_bandwidth_gbps": None,
            **{
                key: value for key, value in latency_metrics.items()
                if key != "latencies_ms"
            },
            **profiler_metrics,
        }
        batch_rows.append(row)

        for iteration, latency_ms in enumerate(latency_metrics["latencies_ms"], start=1):
            latency_rows.append({
                "batch_size": batch_size,
                "iteration": iteration,
                "latency_ms": latency_ms,
                "throughput_images_per_sec": batch_size * 1000 / latency_ms,
            })

        for name, stats in kernel_events[:TOP_KERNELS]:
            kernel_rows.append({
                "batch_size": batch_size,
                "kernel_name": name,
                "call_count": stats["count"],
                "kernel_time_ms": stats["time_us"] / 1000,
                "kernel_time_per_call_us": (
                    stats["time_us"] / stats["count"]
                ),
                "profiled_iterations": PROFILE_ITERATIONS,
            })

        print(
            f"latency={row['latency_median_ms']:.3f} ms median, "
            f"{row['throughput_images_per_sec']:.1f} img/s; "
            f"GPU util={row['gpu_util_avg_pct']}%; "
            f"allocated/reserved={row['peak_allocated_mib']:.1f}/"
            f"{row['peak_reserved_mib']:.1f} MiB; "
            f"kernel={row['cuda_kernel_time_ms_per_inference']:.2f} ms/inference; "
            f"launch={row['cpu_launch_api_time_ms_per_inference']:.2f} ms/inference"
        )

    BATCH_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (BATCH_RESULTS_CSV, batch_rows),
        (KERNEL_RESULTS_CSV, kernel_rows),
        (LATENCY_RESULTS_CSV, latency_rows),
    ):
        with path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    _write_report(batch_rows, kernel_rows, counter_status, device_properties)
    print(f"\nBatch metrics: {BATCH_RESULTS_CSV}")
    print(f"Kernel metrics: {KERNEL_RESULTS_CSV}")
    print(f"Latency samples: {LATENCY_RESULTS_CSV}")
    print(f"Markdown report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

# Profiles compiled FP16 channels-last ResNet-50 across batch sizes to measure utilization, memory, launch overhead, and top kernels.
