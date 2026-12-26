import csv
import statistics
from pathlib import Path

import numpy as np
import torch

from src.data import get_loaders
from src.models.resnet import get_model

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
EAGER_BATCH_SIZES = {1, 8, 16, 32}
MAX_BATCH_SIZE = max(BATCH_SIZES)
WARMUP_ITERATIONS = 30
INDEPENDENT_RUNS = 5
GRAPH_REPLAYS = 100
THROUGHPUT_TRADEOFF_FRACTION = 0.95
PREDICTION_AGREEMENT_THRESHOLD_PCT = 100.0
RAW_RESULTS_PATH = Path("results/batch_scaling_raw.csv")
SUMMARY_PATH = Path("results/batch_scaling_summary.csv")
REPORT_PATH = Path("results/batch_scaling_report.md")


def _build_model(checkpoint, compiled):
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)
    if compiled:
        torch._dynamo.reset()
        model = torch.compile(model)
    return model


def _forward(model, inputs):
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.float16
    ):
        return model(inputs)


def _is_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _run_graph_trials(model, inputs, batch_size, baseline_predictions):
    latency_samples = []
    sustained_throughputs = []
    allocated_peaks = []
    reserved_peaks = []
    agreeing = 0
    compared = 0

    for run in range(1, INDEPENDENT_RUNS + 1):
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(WARMUP_ITERATIONS):
                _forward(model, inputs)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            graph_output = _forward(model, inputs)
        graph.replay()
        torch.cuda.synchronize()

        predictions = graph_output.argmax(dim=1).cpu()
        agreeing += (predictions == baseline_predictions).sum().item()
        compared += batch_size

        event_pairs = []
        for _ in range(GRAPH_REPLAYS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            event_pairs.append((start, end))
        torch.cuda.synchronize()
        run_latencies = [start.elapsed_time(end) for start, end in event_pairs]
        latency_samples.extend(run_latencies)

        throughput_start = torch.cuda.Event(enable_timing=True)
        throughput_end = torch.cuda.Event(enable_timing=True)
        throughput_start.record()
        for _ in range(GRAPH_REPLAYS):
            graph.replay()
        throughput_end.record()
        torch.cuda.synchronize()
        sustained_elapsed_ms = throughput_start.elapsed_time(throughput_end)
        sustained_throughputs.append(
            batch_size * GRAPH_REPLAYS * 1000 / sustained_elapsed_ms
        )

        allocated_peaks.append(torch.cuda.max_memory_allocated() / 1024**2)
        reserved_peaks.append(torch.cuda.max_memory_reserved() / 1024**2)
        del graph_output, graph

        print(f"    run {run}/{INDEPENDENT_RUNS} complete")

    return {
        "latency_samples_ms": latency_samples,
        "sustained_throughputs": sustained_throughputs,
        "allocated_peaks_mib": allocated_peaks,
        "reserved_peaks_mib": reserved_peaks,
        "prediction_agreement_pct": 100 * agreeing / compared,
    }


def _summary(configuration, measurements, batch_size):
    latencies = measurements["latency_samples_ms"]
    run_throughputs = measurements["sustained_throughputs"]
    mean_latency_ms = statistics.mean(latencies)
    return {
        "configuration": configuration,
        "batch_size": batch_size,
        "status": "measured",
        "skip_reason": "",
        "runs": INDEPENDENT_RUNS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "graph_replays_per_run": GRAPH_REPLAYS,
        "latency_mean_ms": mean_latency_ms,
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
        "latency_std_ms": statistics.stdev(latencies),
        "sustained_throughput_mean_images_per_sec": statistics.mean(run_throughputs),
        "sustained_throughput_std_images_per_sec": statistics.stdev(run_throughputs),
        "peak_allocated_mean_mib": statistics.mean(measurements["allocated_peaks_mib"]),
        "peak_allocated_std_mib": statistics.stdev(measurements["allocated_peaks_mib"]),
        "peak_reserved_mean_mib": statistics.mean(measurements["reserved_peaks_mib"]),
        "peak_reserved_std_mib": statistics.stdev(measurements["reserved_peaks_mib"]),
        "prediction_agreement_pct": measurements["prediction_agreement_pct"],
        "prediction_agreement_threshold_pct": PREDICTION_AGREEMENT_THRESHOLD_PCT,
        "prediction_status": (
            "pass"
            if measurements["prediction_agreement_pct"] >= PREDICTION_AGREEMENT_THRESHOLD_PCT
            else "fail"
        ),
        "memory_format": "channels_last",
        "precision": "FP16 autocast",
        "cuda_device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
    }


def _skipped_summary(configuration, batch_size, reason):
    return {
        "configuration": configuration,
        "batch_size": batch_size,
        "status": "skipped_oom",
        "skip_reason": reason,
        "runs": INDEPENDENT_RUNS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "graph_replays_per_run": GRAPH_REPLAYS,
        "memory_format": "channels_last",
        "precision": "FP16 autocast",
        "cuda_device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
    }


def _write_report(rows):
    valid_rows = [row for row in rows if row["status"] == "measured"]
    compiled_rows = [row for row in valid_rows if row["configuration"] == "compiled"]
    if not valid_rows:
        raise RuntimeError("No batch-size configurations completed successfully.")

    peak_throughput = max(
        row["sustained_throughput_mean_images_per_sec"] for row in valid_rows
    )
    best_throughput = max(
        valid_rows,
        key=lambda row: row["sustained_throughput_mean_images_per_sec"],
    )
    best_single_latency = min(
        valid_rows,
        key=lambda row: row["latency_p50_ms"],
    )
    tradeoff_candidates = [
        row for row in valid_rows
        if row["sustained_throughput_mean_images_per_sec"]
        >= peak_throughput * THROUGHPUT_TRADEOFF_FRACTION
    ]
    best_tradeoff = min(tradeoff_candidates, key=lambda row: row["latency_p50_ms"])

    lines = [
        "# ResNet-50 Batch-Size Scaling Report",
        "",
        f"- GPU: {torch.cuda.get_device_name()}",
        f"- Checkpoint: `{CHECKPOINT_PATH}`",
        "- Workload: FP16 autocast, channels-last; eager at batches 1/8/16/32, "
        "compiled at all requested sizes",
        f"- Measurement: {INDEPENDENT_RUNS} runs, {WARMUP_ITERATIONS} warmups, "
        f"{GRAPH_REPLAYS} CUDA Graph replays per run",
        "- Inputs: identical validation-image prefixes for each batch size across modes",
        "",
        "## Results",
        "",
        "| Execution | Batch | P50 (ms) | P95 (ms) | P99 (ms) | "
        "Sustained img/s | Peak allocated (MiB) | Peak reserved (MiB) | "
        "Prediction agreement | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in valid_rows:
        lines.append(
            f"| {row['configuration']} | {row['batch_size']} | "
            f"{row['latency_p50_ms']:.3f} | {row['latency_p95_ms']:.3f} | "
            f"{row['latency_p99_ms']:.3f} | "
            f"{row['sustained_throughput_mean_images_per_sec']:.1f} | "
            f"{row['peak_allocated_mean_mib']:.1f} | "
            f"{row['peak_reserved_mean_mib']:.1f} | "
            f"{row['prediction_agreement_pct']:.2f}% | {row['prediction_status']} |"
        )
    for row in rows:
        if row["status"] == "skipped_oom":
            lines.append(
                f"| {row['configuration']} | {row['batch_size']} | n/a | n/a | n/a | "
                f"n/a | n/a | n/a | n/a | skipped (OOM) |"
            )

    largest_successful = max(row["batch_size"] for row in compiled_rows) if compiled_rows else None
    skipped_compiled = [
        row["batch_size"] for row in rows
        if row["configuration"] == "compiled" and row["status"] == "skipped_oom"
    ]
    lines.extend([
        "",
        "## Recommended points",
        "",
        f"- Best sustained throughput: **{best_throughput['configuration']} batch "
        f"{best_throughput['batch_size']}** at "
        f"{best_throughput['sustained_throughput_mean_images_per_sec']:.1f} images/s.",
        f"- Best single-request latency (P50): **{best_single_latency['configuration']} "
        f"batch {best_single_latency['batch_size']}** at "
        f"{best_single_latency['latency_p50_ms']:.3f} ms.",
        f"- Best throughput/latency trade-off: **{best_tradeoff['configuration']} "
        f"batch {best_tradeoff['batch_size']}**, the lowest-P50 configuration within "
        f"{THROUGHPUT_TRADEOFF_FRACTION:.0%} of peak sustained throughput "
        f"({best_tradeoff['sustained_throughput_mean_images_per_sec']:.1f} images/s, "
        f"{best_tradeoff['latency_p50_ms']:.3f} ms P50).",
        f"- Largest compiled batch measured successfully: **{largest_successful}**. "
        + (
            f"Compiled batches skipped due to OOM: {', '.join(map(str, sorted(skipped_compiled)))}."
            if skipped_compiled else "No requested compiled batch size exceeded available memory."
        ),
        "",
        "CUDA Graph capture and warmup are excluded from latency samples; graph replays "
        "are used for both per-replay latency and sustained-throughput timing. Eager "
        "measurements are included only at batch sizes 1, 8, 16, and 32. Prediction "
        "agreement is checked against an eager FP16/channels-last forward on the same "
        "fixed batch prefix.",
        "",
        "## Reproduction",
        "",
        "Run `python -m src.benchmarking.benchmark_batch_scaling`. Raw graph replay and "
        "sustained-throughput observations are in `results/batch_scaling_raw.csv`; "
        "aggregated rows and status are in `results/batch_scaling_summary.csv`.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    _, validation_loader, _ = get_loaders("data", batch_size=MAX_BATCH_SIZE)
    fixed_inputs, _ = next(iter(validation_loader))
    if len(fixed_inputs) < MAX_BATCH_SIZE:
        raise RuntimeError(
            f"Need {MAX_BATCH_SIZE} validation images; found {len(fixed_inputs)}."
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    batch_sizes_to_run = [
        (batch_size, execution)
        for batch_size in BATCH_SIZES
        for execution in (
            ("eager", "compiled")
            if batch_size in EAGER_BATCH_SIZES
            else ("compiled",)
        )
    ]
    raw_rows = []
    summary_rows = []

    print(
        f"GPU: {torch.cuda.get_device_name()} | batch sizes: {BATCH_SIZES} | "
        f"eager comparison sizes: {sorted(EAGER_BATCH_SIZES)} | "
        f"runs={INDEPENDENT_RUNS} | warmup={WARMUP_ITERATIONS} | "
        f"graph replays={GRAPH_REPLAYS}"
    )

    for batch_size, execution in batch_sizes_to_run:
        configuration = execution
        print(f"\n{configuration} batch {batch_size}")
        inputs = None
        eager_model = None
        model = None
        try:
            torch.cuda.empty_cache()
            inputs = fixed_inputs[:batch_size].to(
                DEVICE, non_blocking=True
            ).contiguous(memory_format=torch.channels_last)
            eager_model = _build_model(checkpoint, compiled=False)
            with torch.inference_mode():
                eager_logits = _forward(eager_model, inputs)
            torch.cuda.synchronize()
            eager_predictions = eager_logits.argmax(dim=1).cpu()
            del eager_logits

            if execution == "eager":
                model = eager_model
            else:
                del eager_model
                eager_model = None
                torch.cuda.empty_cache()
                model = _build_model(checkpoint, compiled=True)

            measurements = _run_graph_trials(
                model,
                inputs,
                batch_size,
                eager_predictions,
            )
            summary = _summary(configuration, measurements, batch_size)
            summary.update({
                "checkpoint": str(CHECKPOINT_PATH),
                "seed_input_source": "ordered validation-image prefix",
                "prediction_sample_count": batch_size,
                "status": (
                    "measured"
                    if summary["prediction_status"] == "pass"
                    else "prediction_mismatch"
                ),
            })
            summary_rows.append(summary)
            for run in range(1, INDEPENDENT_RUNS + 1):
                run_start = (run - 1) * GRAPH_REPLAYS
                run_end = run * GRAPH_REPLAYS
                run_latencies = measurements["latency_samples_ms"][run_start:run_end]
                for replay, latency_ms in enumerate(run_latencies, start=1):
                    raw_rows.append({
                        "configuration": configuration,
                        "batch_size": batch_size,
                        "run": run,
                        "sample_type": "graph_replay_latency",
                        "sample": replay,
                        "latency_ms": latency_ms,
                        "throughput_images_per_sec": batch_size * 1000 / latency_ms,
                        "sustained_throughput_images_per_sec": "",
                        "peak_allocated_mib": measurements["allocated_peaks_mib"][run - 1],
                        "peak_reserved_mib": measurements["reserved_peaks_mib"][run - 1],
                    })
                raw_rows.append({
                    "configuration": configuration,
                    "batch_size": batch_size,
                    "run": run,
                    "sample_type": "sustained_throughput",
                    "sample": 1,
                    "latency_ms": "",
                    "throughput_images_per_sec": "",
                    "sustained_throughput_images_per_sec": (
                        measurements["sustained_throughputs"][run - 1]
                    ),
                    "peak_allocated_mib": measurements["allocated_peaks_mib"][run - 1],
                    "peak_reserved_mib": measurements["reserved_peaks_mib"][run - 1],
                })

            print(
                f"P50={summary['latency_p50_ms']:.3f} ms | "
                f"throughput={summary['sustained_throughput_mean_images_per_sec']:.1f} img/s | "
                f"agreement={summary['prediction_agreement_pct']:.1f}% | "
                f"allocated/reserved={summary['peak_allocated_mean_mib']:.1f}/"
                f"{summary['peak_reserved_mean_mib']:.1f} MiB"
            )
            del model
            model = None
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if not _is_oom(error):
                raise
            reason = str(error).splitlines()[0]
            print(f"Skipped due to GPU memory: {reason}")
            summary_rows.append(_skipped_summary(configuration, batch_size, reason))
            torch.cuda.empty_cache()
        finally:
            if model is not None:
                del model
            if eager_model is not None:
                del eager_model
            if inputs is not None:
                del inputs
            torch.cuda.empty_cache()

    RAW_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_RESULTS_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    with SUMMARY_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    _write_report(summary_rows)
    print(f"\nRaw samples: {RAW_RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Report: {REPORT_PATH}")

    if any(row.get("status") == "prediction_mismatch" for row in summary_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# Benchmarks FP16 channels-last ResNet-50 latency percentiles (P50/P95/P99), sustained throughput, and memory across batch sizes 1 to 64.
