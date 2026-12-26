import csv
import statistics
import subprocess
import threading
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from src.data import get_loaders
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZES = (1, 8, 16, 32)
WARMUP_ITERATIONS = 30
MEASUREMENT_RUNS = 3
ITERATIONS_PER_RUN = 50
UTILIZATION_SAMPLE_MS = 200
RESULTS_CSV = Path("results/inference_resource_batch_scaling.csv")
REPORT_PATH = Path("results/inference_resource_report.md")


def _start_gpu_sampler():
    process = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
            f"--loop-ms={UTILIZATION_SAMPLE_MS}",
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
                gpu_util, memory_util = (int(value.strip()) for value in line.split(","))
            except ValueError:
                continue
            samples.append((gpu_util, memory_util))

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    return process, thread, samples


def _stop_gpu_sampler(sampler):
    process, thread, samples = sampler
    process.terminate()
    process.wait()
    thread.join()
    return samples


def _benchmark_batch(model, all_images, batch_size):
    images = all_images[:batch_size].to(DEVICE).contiguous(
        memory_format=torch.channels_last
    )
    torch.cuda.empty_cache()

    def forward():
        with torch.autocast("cuda", dtype=torch.float16):
            model(images)

    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    sampler = _start_gpu_sampler()
    latency_samples_ms = []
    with torch.inference_mode():
        for _ in range(MEASUREMENT_RUNS):
            events = []
            for _ in range(ITERATIONS_PER_RUN):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward()
                end.record()
                events.append((start, end))
            torch.cuda.synchronize()
            latency_samples_ms.extend(
                start.elapsed_time(end) for start, end in events
            )
    utilization_samples = _stop_gpu_sampler(sampler)

    average_latency_ms = statistics.mean(latency_samples_ms)
    result = {
        "batch_size": batch_size,
        "latency_mean_ms": average_latency_ms,
        "latency_median_ms": statistics.median(latency_samples_ms),
        "latency_p95_ms": float(np.percentile(latency_samples_ms, 95)),
        "latency_std_ms": statistics.stdev(latency_samples_ms),
        "throughput_images_per_sec": batch_size * 1000 / average_latency_ms,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "current_allocated_mib": torch.cuda.memory_allocated() / 1024**2,
        "current_reserved_mib": torch.cuda.memory_reserved() / 1024**2,
        "gpu_util_avg_pct": (
            statistics.mean(sample[0] for sample in utilization_samples)
            if utilization_samples else None
        ),
        "gpu_util_max_pct": (
            max(sample[0] for sample in utilization_samples)
            if utilization_samples else None
        ),
        "memory_util_avg_pct": (
            statistics.mean(sample[1] for sample in utilization_samples)
            if utilization_samples else None
        ),
        "utilization_sample_count": len(utilization_samples),
    }
    return result


def _profile_launches(model, images):
    def forward():
        with torch.autocast("cuda", dtype=torch.float16):
            model(images)

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
    ) as profiler:
        with torch.inference_mode():
            for _ in range(5):
                forward()
    torch.cuda.synchronize()

    launch_events = [
        event for event in profiler.key_averages()
        if event.key.lower().startswith(("cudalaunch", "culaunch"))
    ]
    host_launch_ms = sum(
        event.self_cpu_time_total for event in launch_events
    ) / 1000
    kernel_ms = sum(
        float(event.device_time_total or 0.0)
        for event in profiler.events()
        if getattr(event, "activity_type", "") == "kernel"
    ) / 1000
    launch_count = sum(event.count for event in launch_events)
    return {
        "profiled_iterations": 5,
        "host_launch_api_ms_total": host_launch_ms,
        "host_launch_api_ms_per_inference": host_launch_ms / 5,
        "cuda_kernel_ms_total": kernel_ms,
        "cuda_kernel_ms_per_inference": kernel_ms / 5,
        "launch_api_calls": launch_count,
        "launch_api_calls_per_inference": launch_count / 5,
    }


def _format_mib(value):
    return "n/a" if value is None else f"{value:.1f}"


def _write_report(rows, launch_profile, device_properties):
    baseline = rows[0]
    batch_one_throughput = baseline["throughput_images_per_sec"]
    batch_32 = rows[-1]
    growth = batch_32["throughput_images_per_sec"] / batch_one_throughput
    per_image_latency = {
        row["batch_size"]: row["latency_mean_ms"] / row["batch_size"]
        for row in rows
    }
    launch_ratio = (
        launch_profile["host_launch_api_ms_per_inference"]
        / launch_profile["cuda_kernel_ms_per_inference"]
        if launch_profile["cuda_kernel_ms_per_inference"] else float("nan")
    )

    table = [
        "| Batch | Mean latency (ms) | P95 (ms) | Images/s | "
        "Peak allocated (MiB) | Peak reserved (MiB) | GPU util avg/max | "
        "Memory util avg |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        utilization = (
            f"{row['gpu_util_avg_pct']:.1f}/{row['gpu_util_max_pct']}%"
            if row["gpu_util_avg_pct"] is not None else "n/a"
        )
        memory_util = (
            f"{row['memory_util_avg_pct']:.1f}%"
            if row["memory_util_avg_pct"] is not None else "n/a"
        )
        table.append(
            f"| {row['batch_size']} | {row['latency_mean_ms']:.3f} | "
            f"{row['latency_p95_ms']:.3f} | "
            f"{row['throughput_images_per_sec']:.1f} | "
            f"{row['peak_allocated_mib']:.1f} | "
            f"{row['peak_reserved_mib']:.1f} | {utilization} | {memory_util} |"
        )

    lines = [
        "# ResNet-50 Inference GPU Resource Analysis",
        "",
        f"- GPU: {device_properties.name}",
        f"- Compute capability: {device_properties.major}.{device_properties.minor}; "
        f"SMs: {device_properties.multi_processor_count}",
        f"- PyTorch: {torch.__version__}; inference: FP16 autocast, channels-last, eager",
        f"- Batch scaling: warmup {WARMUP_ITERATIONS}; "
        f"{MEASUREMENT_RUNS} runs x {ITERATIONS_PER_RUN} CUDA-event iterations per batch",
        "- Timing input: fixed prefix of one held-out test batch of 32 images",
        "",
        "## Batch Scaling and Memory",
        "",
        *table,
        "",
        "`allocated` is live PyTorch tensor memory; `reserved` includes caching-allocator "
        "blocks. nvidia-smi utilization is sampled for the whole device and may include "
        "other processes; memory utilization is not a bandwidth value.",
        "",
        "## Launch and Kernel Timing",
        "",
        f"Across {launch_profile['profiled_iterations']} profiled batch-16 inferences, "
        f"the profiler recorded {launch_profile['launch_api_calls']} CUDA launch API "
        f"calls ({launch_profile['launch_api_calls_per_inference']:.1f} per inference), "
        f"{launch_profile['host_launch_api_ms_total']:.3f} ms total host launch API time "
        f"({launch_profile['host_launch_api_ms_per_inference']:.3f} ms/inference), and "
        f"{launch_profile['cuda_kernel_ms_total']:.3f} ms total device kernel time "
        f"({launch_profile['cuda_kernel_ms_per_inference']:.3f} ms/inference).",
        f"The host-launch/kernel-time ratio is {launch_ratio:.1%}; these are overlapping "
        "timelines and are not additive wall time.",
        "",
        "## Occupancy and DRAM Bandwidth",
        "",
        "Not measured: Nsight Compute exposes occupancy and DRAM-throughput sections, "
        "but counter collection failed with `ERR_NVGPUCTRPERM` on this device. "
        "No occupancy percentage or physical memory bandwidth is inferred from "
        "nvidia-smi utilization or allocator statistics.",
        "",
        "## Assessment",
        "",
        f"Throughput rises {growth:.2f}x from batch 1 to batch 32; per-image latency "
        f"changes from {per_image_latency[1]:.3f} ms at batch 1 to "
        f"{per_image_latency[32]:.3f} ms at batch 32. This scaling indicates that "
        "small batches leave more GPU parallelism unused and have a larger fixed/launch "
        "cost per image.",
        f"At batch 16, host launch API time is {launch_ratio:.1%} of summed kernel time "
        "(with overlap), so the steady-state batch-16 workload is not primarily "
        "host-launch-bound. Convolutions dominate the earlier profiler trace, and the "
        "batch-size scaling is consistent with compute/occupancy limits at larger "
        "batches. A definitive compute-bound versus memory-bound classification is "
        "not possible without the denied SM and DRAM counters; treat compute-bound as "
        "the leading hypothesis, not a measured roofline result.",
        "",
        "## Reproduction",
        "",
        "Run `python -m experiments.profiling.analyze_inference_resources`. Batch metrics are "
        "written to `results/inference_resource_batch_scaling.csv`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This analysis requires CUDA.")

    _, _, test_loader = get_loaders("data", batch_size=max(BATCH_SIZES))
    images, _ = next(iter(test_loader))

    checkpoint = torch.load(
        "results/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)

    rows = []
    print(
        f"GPU: {torch.cuda.get_device_name()} | batches: {BATCH_SIZES} | "
        f"FP16 autocast, channels-last, eager"
    )
    for batch_size in BATCH_SIZES:
        result = _benchmark_batch(model, images, batch_size)
        rows.append(result)
        print(
            f"batch={batch_size:2d} latency={result['latency_median_ms']:.3f} ms "
            f"throughput={result['throughput_images_per_sec']:.1f} img/s "
            f"allocated={result['peak_allocated_mib']:.1f} MiB "
            f"reserved={result['peak_reserved_mib']:.1f} MiB "
            f"GPU util={_format_mib(result['gpu_util_avg_pct'])}%"
        )

    profile_images = images[:16].to(DEVICE).contiguous(
        memory_format=torch.channels_last
    )
    launch_profile = _profile_launches(model, profile_images)
    device_properties = torch.cuda.get_device_properties(0)

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _write_report(rows, launch_profile, device_properties)
    print(f"\nBatch data: {RESULTS_CSV}")
    print(f"Analysis report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

# Measures eager ResNet-50 batch scaling, GPU utilization, memory peaks, and profiler kernel launch statistics.
