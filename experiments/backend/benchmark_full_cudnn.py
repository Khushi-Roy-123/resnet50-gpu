import copy
import csv
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast

from src.data import get_loaders
from src.models.resnet import get_model

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
BATCH_SIZE = 16
INPUT_SHAPE = (16, 3, 224, 224)
SEED = 42
WARMUP_ITERATIONS = 30
GRAPH_REPLAYS = 100
INDEPENDENT_RUNS = 5
MIN_PREDICTION_AGREEMENT_PCT = 99.9
MAX_VALIDATION_ACCURACY_DROP_PP = 0.2
RAW_RESULTS_PATH = Path("results/full_cudnn_benchmark_runs.csv")
SUMMARY_PATH = Path("results/full_cudnn_benchmark_summary.csv")

BASELINE_NAME = "eager_fp16_channels_last_cudnn_benchmark_disabled"
CONFIGURATIONS = (
    {
        "name": "compiled_fp16_channels_last_cudnn_benchmark_disabled",
        "cudnn_benchmark": False,
    },
    {
        "name": "compiled_fp16_channels_last_cudnn_benchmark_enabled",
        "cudnn_benchmark": True,
    },
)


def _build_model(checkpoint, compiled):
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)
    if compiled:
        torch._dynamo.reset()
        model = torch.compile(model)
    return model


def _forward(model, inputs):
    with torch.inference_mode(), autocast("cuda", dtype=torch.float16):
        return model(inputs)


def _benchmark_run(checkpoint, inputs, cudnn_benchmark):
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.cuda.empty_cache()
    model = _build_model(checkpoint, compiled=True)

    print("  compiling and warming up outside the measured region...")
    for _ in range(WARMUP_ITERATIONS):
        _forward(model, inputs)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = _forward(model, inputs)
    graph.replay()
    torch.cuda.synchronize()

    latency_samples_ms = []
    for _ in range(GRAPH_REPLAYS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        latency_samples_ms.append((start, end))
    torch.cuda.synchronize()

    latencies = [start.elapsed_time(end) for start, end in latency_samples_ms]
    peak_allocated_mib = torch.cuda.max_memory_allocated() / 1024**2
    peak_reserved_mib = torch.cuda.max_memory_reserved() / 1024**2

    del graph_output, graph, model
    torch.cuda.empty_cache()
    return latencies, peak_allocated_mib, peak_reserved_mib


def _evaluate_model(checkpoint, loader, compiled, cudnn_benchmark):
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.cuda.empty_cache()
    model = _build_model(checkpoint, compiled)
    logits_by_image = []
    labels_by_image = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True).contiguous(
                memory_format=torch.channels_last
            )
            logits_by_image.append(_forward(model, images).float().cpu())
            labels_by_image.append(labels.cpu())

    torch.cuda.synchronize()
    del model
    torch.cuda.empty_cache()
    logits = torch.cat(logits_by_image)
    labels = torch.cat(labels_by_image)
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item() * 100
    return logits, predictions, labels, accuracy


def _summary_row(config, latencies, allocated_peaks, reserved_peaks):
    average_latency_ms = statistics.mean(latencies)
    return {
        "configuration": config["name"],
        "execution": "torch.compile",
        "precision": "FP16 autocast",
        "memory_format": "channels_last",
        "cudnn_benchmark": config["cudnn_benchmark"],
        "batch_size": BATCH_SIZE,
        "independent_runs": INDEPENDENT_RUNS,
        "graph_replays_per_run": GRAPH_REPLAYS,
        "warmup_iterations": WARMUP_ITERATIONS,
        "latency_mean_ms": average_latency_ms,
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_std_ms": statistics.stdev(latencies),
        "run_mean_latency_std_ms": statistics.stdev([
            statistics.mean(latencies[run * GRAPH_REPLAYS:(run + 1) * GRAPH_REPLAYS])
            for run in range(INDEPENDENT_RUNS)
        ]),
        "throughput_images_per_sec": BATCH_SIZE * 1000 / average_latency_ms,
        "peak_allocated_mean_mib": statistics.mean(allocated_peaks),
        "peak_allocated_std_mib": statistics.stdev(allocated_peaks),
        "peak_reserved_mean_mib": statistics.mean(reserved_peaks),
        "peak_reserved_std_mib": statistics.stdev(reserved_peaks),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    generator = torch.Generator().manual_seed(SEED)
    inputs = torch.randn(
        INPUT_SHAPE,
        generator=generator,
        dtype=torch.float32,
    ).to(DEVICE).contiguous(memory_format=torch.channels_last)

    _, validation_loader, _ = get_loaders("data", batch_size=BATCH_SIZE)
    original_cudnn_benchmark = torch.backends.cudnn.benchmark
    raw_rows = []
    summaries = []

    try:
        torch.backends.cudnn.benchmark = False
        print(f"Evaluating existing eager baseline: {BASELINE_NAME}")
        baseline_logits, baseline_predictions, labels, baseline_accuracy = (
            _evaluate_model(
                checkpoint,
                validation_loader,
                compiled=False,
                cudnn_benchmark=False,
            )
        )

        for config in CONFIGURATIONS:
            print(f"\nConfiguration: {config['name']}")
            latencies = []
            allocated_peaks = []
            reserved_peaks = []

            for run in range(1, INDEPENDENT_RUNS + 1):
                print(f"Run {run}/{INDEPENDENT_RUNS}")
                run_latencies, allocated_mib, reserved_mib = _benchmark_run(
                    checkpoint,
                    inputs,
                    config["cudnn_benchmark"],
                )
                latencies.extend(run_latencies)
                allocated_peaks.append(allocated_mib)
                reserved_peaks.append(reserved_mib)

                for iteration, latency_ms in enumerate(run_latencies, start=1):
                    raw_rows.append({
                        "configuration": config["name"],
                        "run": run,
                        "replay": iteration,
                        "batch_size": BATCH_SIZE,
                        "latency_ms": latency_ms,
                        "throughput_images_per_sec": (
                            BATCH_SIZE * 1000 / latency_ms
                        ),
                        "peak_allocated_mib": allocated_mib,
                        "peak_reserved_mib": reserved_mib,
                    })

            candidate_logits, candidate_predictions, candidate_labels, accuracy = (
                _evaluate_model(
                    checkpoint,
                    validation_loader,
                    compiled=True,
                    cudnn_benchmark=config["cudnn_benchmark"],
                )
            )
            if not torch.equal(labels, candidate_labels):
                raise RuntimeError("Validation sample order changed between configurations.")

            agreement_pct = (
                baseline_predictions == candidate_predictions
            ).float().mean().item() * 100
            accuracy_delta_pp = accuracy - baseline_accuracy
            max_abs_error = (
                baseline_logits - candidate_logits
            ).abs().max().item()
            mean_abs_error = (
                baseline_logits - candidate_logits
            ).abs().mean().item()
            summary = _summary_row(
                config,
                latencies,
                allocated_peaks,
                reserved_peaks,
            )
            summary.update({
                "baseline_name": BASELINE_NAME,
                "baseline_validation_accuracy_pct": baseline_accuracy,
                "validation_accuracy_pct": accuracy,
                "validation_accuracy_delta_pp": accuracy_delta_pp,
                "prediction_agreement_pct": agreement_pct,
                "max_abs_logit_error": max_abs_error,
                "mean_abs_logit_error": mean_abs_error,
                "prediction_agreement_threshold_pct": MIN_PREDICTION_AGREEMENT_PCT,
                "max_validation_accuracy_drop_pp": MAX_VALIDATION_ACCURACY_DROP_PP,
                "prediction_agreement_status": (
                    "pass"
                    if agreement_pct >= MIN_PREDICTION_AGREEMENT_PCT
                    else "fail"
                ),
                "accuracy_status": (
                    "pass"
                    if accuracy_delta_pp >= -MAX_VALIDATION_ACCURACY_DROP_PP
                    else "fail"
                ),
                "cuda_device": torch.cuda.get_device_name(),
                "torch_version": torch.__version__,
            })
            summary["status"] = (
                "pass"
                if summary["prediction_agreement_status"] == "pass"
                and summary["accuracy_status"] == "pass"
                else "fail"
            )
            summaries.append(summary)
            print(
                f"mean={summary['latency_mean_ms']:.3f} ms | "
                f"median={summary['latency_median_ms']:.3f} ms | "
                f"p95={summary['latency_p95_ms']:.3f} ms | "
                f"throughput={summary['throughput_images_per_sec']:.1f} img/s | "
                f"allocated={summary['peak_allocated_mean_mib']:.1f} MiB | "
                f"reserved={summary['peak_reserved_mean_mib']:.1f} MiB | "
                f"val_acc={accuracy:.3f}% ({accuracy_delta_pp:+.3f} pp) | "
                f"agreement={agreement_pct:.3f}% | {summary['status'].upper()}"
            )
            del candidate_logits, candidate_predictions, candidate_labels

        RAW_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RAW_RESULTS_PATH.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(raw_rows[0]))
            writer.writeheader()
            writer.writerows(raw_rows)

        with SUMMARY_PATH.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)

        print(f"\nRaw measurements: {RAW_RESULTS_PATH}")
        print(f"Summary and validation checks: {SUMMARY_PATH}")
        if any(summary["status"] != "pass" for summary in summaries):
            raise SystemExit(1)
    finally:
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


if __name__ == "__main__":
    main()

# Compares compiled FP16 channels-last ResNet-50 with torch.backends.cudnn.benchmark disabled vs enabled.
