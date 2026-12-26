import csv
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast

from src.data import get_loaders
from src.models.resnet import get_model

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
BATCH_SIZES = (1, 8, 16, 32)
MAX_BATCH_SIZE = max(BATCH_SIZES)
SEED = 42
WARMUP_ITERATIONS = 30
INDEPENDENT_RUNS = 5
GRAPH_REPLAYS = 100
MIN_PREDICTION_AGREEMENT_PCT = 99.9
MAX_ACCURACY_DROP_PP = 0.2
RAW_PATH = Path("results/final_benchmark_raw.csv")
SUMMARY_PATH = Path("results/final_benchmark_summary.csv")
REPORT_PATH = Path("results/final_benchmark_report.md")

VARIANTS = (
    {"name": "fp32_eager_nchw", "precision": "fp32", "layout": "nchw", "compiled": False},
    {"name": "fp16_eager_nchw", "precision": "fp16", "layout": "nchw", "compiled": False},
    {"name": "fp16_eager_channels_last", "precision": "fp16", "layout": "channels_last", "compiled": False},
    {"name": "fp16_compiled_nchw", "precision": "fp16", "layout": "nchw", "compiled": True},
    {"name": "fp16_compiled_channels_last", "precision": "fp16", "layout": "channels_last", "compiled": True},
)


def _gpu_environment():
    gpu_name = torch.cuda.get_device_name()
    properties = torch.cuda.get_device_properties(0)
    try:
        nvidia = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except Exception:
        nvidia = "unavailable"
    return {
        "gpu": gpu_name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "sm_count": properties.multi_processor_count,
        "driver_version": nvidia,
        "cuda_runtime": torch.version.cuda,
        "torch_version": torch.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def _build_model(checkpoint, layout, compiled):
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    memory_format = torch.channels_last if layout == "channels_last" else torch.contiguous_format
    model = model.to(DEVICE).eval().to(memory_format=memory_format)
    if compiled:
        torch._dynamo.reset()
        model = torch.compile(model)
    return model


def _prepare_inputs(images, layout):
    images = images.to(DEVICE, non_blocking=True)
    if layout == "channels_last":
        return images.contiguous(memory_format=torch.channels_last)
    return images.contiguous()


def _forward(model, inputs, precision):
    if precision == "fp16":
        with torch.inference_mode(), autocast("cuda", dtype=torch.float16):
            return model(inputs)
    with torch.inference_mode():
        return model(inputs)


def _evaluate(checkpoint, validation_loader, variant):
    torch.cuda.empty_cache()
    model = _build_model(checkpoint, variant["layout"], variant["compiled"])
    logits_list = []
    labels_list = []

    for images, labels in validation_loader:
        inputs = _prepare_inputs(images, variant["layout"])
        logits_list.append(_forward(model, inputs, variant["precision"]).float().cpu())
        labels_list.append(labels.cpu())

    torch.cuda.synchronize()
    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list)
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item() * 100
    del model
    torch.cuda.empty_cache()
    return logits, predictions, labels, accuracy


def _benchmark_variant(checkpoint, fixed_inputs, variant):
    raw_rows = []
    all_latencies = []
    run_mean_latencies = []
    allocated_peaks = []
    reserved_peaks = []

    for batch_size in BATCH_SIZES:
        torch.cuda.empty_cache()
        model = _build_model(checkpoint, variant["layout"], variant["compiled"])
        inputs = _prepare_inputs(fixed_inputs[:batch_size], variant["layout"])

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(WARMUP_ITERATIONS):
                _forward(model, inputs, variant["precision"])
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        for run in range(1, INDEPENDENT_RUNS + 1):
            torch.cuda.reset_peak_memory_stats()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = _forward(model, inputs, variant["precision"])
            graph.replay()
            torch.cuda.synchronize()

            event_pairs = []
            for _ in range(GRAPH_REPLAYS):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                event_pairs.append((start, end))
            torch.cuda.synchronize()

            latencies = [start.elapsed_time(end) for start, end in event_pairs]
            all_latencies.extend(latencies)
            run_mean_latencies.append(statistics.mean(latencies))
            allocated_peaks.append(torch.cuda.max_memory_allocated() / 1024**2)
            reserved_peaks.append(torch.cuda.max_memory_reserved() / 1024**2)

            for replay, latency_ms in enumerate(latencies, start=1):
                raw_rows.append({
                    "configuration": variant["name"],
                    "precision": variant["precision"],
                    "layout": variant["layout"],
                    "execution": "compiled" if variant["compiled"] else "eager",
                    "batch_size": batch_size,
                    "run": run,
                    "replay": replay,
                    "latency_ms": latency_ms,
                    "throughput_images_per_sec": batch_size * 1000 / latency_ms,
                    "peak_allocated_mib": allocated_peaks[-1],
                    "peak_reserved_mib": reserved_peaks[-1],
                })
            del graph_output, graph
        del model, inputs
        torch.cuda.empty_cache()

    return raw_rows


def _aggregate_variant(variant, raw_rows):
    rows = []
    for batch_size in BATCH_SIZES:
        selected = [
            row for row in raw_rows
            if row["configuration"] == variant["name"]
            and row["batch_size"] == batch_size
        ]
        latencies = [row["latency_ms"] for row in selected]
        mean_latency = statistics.mean(latencies)
        run_means = []
        allocated = []
        reserved = []
        for run in range(1, INDEPENDENT_RUNS + 1):
            run_latencies = [row["latency_ms"] for row in selected if row["run"] == run]
            run_means.append(statistics.mean(run_latencies))
            allocated.append(selected[(run - 1) * GRAPH_REPLAYS]["peak_allocated_mib"])
            reserved.append(selected[(run - 1) * GRAPH_REPLAYS]["peak_reserved_mib"])
        rows.append({
            "configuration": variant["name"],
            "precision": variant["precision"],
            "layout": variant["layout"],
            "execution": "compiled" if variant["compiled"] else "eager",
            "batch_size": batch_size,
            "independent_runs": INDEPENDENT_RUNS,
            "graph_replays_per_run": GRAPH_REPLAYS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "latency_mean_ms": mean_latency,
            "latency_median_ms": statistics.median(latencies),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "latency_std_ms": statistics.stdev(latencies),
            "run_mean_latency_std_ms": statistics.stdev(run_means),
            "throughput_images_per_sec": batch_size * 1000 / mean_latency,
            "peak_allocated_mean_mib": statistics.mean(allocated),
            "peak_allocated_std_mib": statistics.stdev(allocated),
            "peak_reserved_mean_mib": statistics.mean(reserved),
            "peak_reserved_std_mib": statistics.stdev(reserved),
        })
    return rows


def _write_report(env, summaries):
    baseline_name = "fp32_eager_nchw"
    lines = [
        "# Final ResNet-50 Benchmark Report",
        "",
        "## Environment",
        "",
        f"- GPU: {env['gpu']}",
        f"- Compute capability: {env['compute_capability']}; SMs: {env['sm_count']}",
        f"- NVIDIA driver: {env['driver_version']}",
        f"- CUDA runtime: {env['cuda_runtime']}",
        f"- cuDNN: {env['cudnn_version']}",
        f"- PyTorch: {env['torch_version']}",
        f"- Checkpoint: `{CHECKPOINT_PATH}`",
        "",
        "## Methodology",
        "",
        "- Five independent runs, 30 warmup forwards, and 100 CUDA Graph replay measurements per run.",
        "- The same seeded validation-image prefixes are used for each batch size.",
        "- Compilation, warmup, and graph capture are excluded from timed replay results.",
        "- All memory peaks are reset after warmup and collected after graph capture/replay.",
        "- cuDNN benchmark mode is disabled for the consolidated matrix.",
        "- Experimental CUDA/Triton residual kernels are excluded.",
        "",
        "## Results",
        "",
        "| Configuration | Batch | Mean ms | Median ms | P95 ms | Images/s | "
        "Latency speedup | Throughput speedup | Allocated MiB | Reserved MiB | "
        "Validation accuracy | Baseline agreement |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in summaries:
        baseline = next(
            item for item in summaries
            if item["configuration"] == baseline_name
            and item["batch_size"] == row["batch_size"]
        )
        latency_speedup = baseline["latency_mean_ms"] / row["latency_mean_ms"]
        throughput_speedup = row["throughput_images_per_sec"] / baseline["throughput_images_per_sec"]
        lines.append(
            f"| {row['configuration']} | {row['batch_size']} | "
            f"{row['latency_mean_ms']:.3f} | {row['latency_median_ms']:.3f} | "
            f"{row['latency_p95_ms']:.3f} | {row['throughput_images_per_sec']:.1f} | "
            f"{latency_speedup:.2f}x | {throughput_speedup:.2f}x | "
            f"{row['peak_allocated_mean_mib']:.1f} | {row['peak_reserved_mean_mib']:.1f} | "
            f"{row['validation_accuracy_pct']:.3f}% | "
            f"{row['prediction_agreement_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## Reproduction",
        "",
        "Run `python -m src.benchmarking.final_benchmark`.",
        "Raw graph replay measurements are in `results/final_benchmark_raw.csv`; "
        "aggregated batch/configuration results are in `results/final_benchmark_summary.csv`.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    env = _gpu_environment()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    _, validation_loader, _ = get_loaders("data", batch_size=MAX_BATCH_SIZE)
    fixed_inputs, _ = next(iter(validation_loader))
    if len(fixed_inputs) < MAX_BATCH_SIZE:
        raise RuntimeError(f"Fixed validation prefix has only {len(fixed_inputs)} images.")

    evaluation = {}
    for variant in VARIANTS:
        print(f"Evaluating validation accuracy: {variant['name']}")
        logits, predictions, labels, accuracy = _evaluate(checkpoint, validation_loader, variant)
        evaluation[variant["name"]] = {
            "logits": logits,
            "predictions": predictions,
            "labels": labels,
            "accuracy": accuracy,
        }

    baseline = evaluation["fp32_eager_nchw"]
    raw_rows = []
    summaries = []
    for variant in VARIANTS:
        print(f"\nBenchmarking: {variant['name']}")
        variant_raw = _benchmark_variant(checkpoint, fixed_inputs, variant)
        raw_rows.extend(variant_raw)
        candidate = evaluation[variant["name"]]
        if not torch.equal(baseline["labels"], candidate["labels"]):
            raise RuntimeError("Validation sample order changed between configurations.")
        agreement = (baseline["predictions"] == candidate["predictions"]).float().mean().item() * 100
        accuracy_delta = candidate["accuracy"] - baseline["accuracy"]

        for summary in _aggregate_variant(variant, variant_raw):
            summary.update({
                "validation_accuracy_pct": candidate["accuracy"],
                "baseline_accuracy_pct": baseline["accuracy"],
                "validation_accuracy_delta_pp": accuracy_delta,
                "prediction_agreement_pct": agreement,
                "prediction_status": "pass" if agreement >= MIN_PREDICTION_AGREEMENT_PCT else "fail",
                "accuracy_status": "pass" if accuracy_delta >= -MAX_ACCURACY_DROP_PP else "fail",
                "max_accuracy_drop_pp": MAX_ACCURACY_DROP_PP,
                "gpu": env["gpu"],
                "sm_count": env["sm_count"],
                "compute_capability": env["compute_capability"],
                "driver_version": env["driver_version"],
                "cuda_runtime": env["cuda_runtime"],
                "cudnn_version": env["cudnn_version"],
                "torch_version": env["torch_version"],
                "checkpoint": str(CHECKPOINT_PATH),
            })
            summaries.append(summary)

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    with SUMMARY_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    _write_report(env, summaries)
    print(f"\nRaw measurements: {RAW_PATH}")
    print(f"Aggregated results: {SUMMARY_PATH}")
    print(f"Markdown report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

# Canonical full-model benchmark evaluating 5 precision/layout/compile configurations across batches 1, 8, 16, and 32 with CUDA Graphs and accuracy checks.
