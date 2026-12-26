import json
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast
from torchvision import models

from src.data import get_loaders

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
REPORT_JSON = Path("results/resnet_regression_report.json")
REPORT_MARKDOWN = Path("results/resnet_regression_summary.md")
BATCH_SIZE = 16
WARMUP_ITERATIONS = 30
MEASUREMENT_RUNS = 3
ITERATIONS_PER_RUN = 50
MIN_PREDICTION_AGREEMENT_PCT = 99.9
MAX_ACCURACY_DROP_PP = 0.2

BASELINE = {
    "name": "original_eager_fp16",
    "execution": "eager",
    "memory_format": torch.contiguous_format,
}
OPTIMIZED = {
    "name": "compiled_fp16_channels_last",
    "execution": "compiled",
    "memory_format": torch.channels_last,
}


def _build_model(checkpoint):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(
        model.fc.in_features,
        len(checkpoint["classes"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def _prepare_images(images, memory_format):
    images = images.to(DEVICE, non_blocking=True)
    if memory_format == torch.channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def _run_forward(model, images):
    with torch.inference_mode(), autocast("cuda", dtype=torch.float16):
        return model(images)


def _benchmark(model, sample_images):
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            _run_forward(model, sample_images)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    latency_samples_ms = []
    with torch.inference_mode():
        for _ in range(MEASUREMENT_RUNS):
            events = []
            for _ in range(ITERATIONS_PER_RUN):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _run_forward(model, sample_images)
                end.record()
                events.append((start, end))
            torch.cuda.synchronize()
            latency_samples_ms.extend(
                start.elapsed_time(end) for start, end in events
            )

    average_latency_ms = statistics.mean(latency_samples_ms)
    return {
        "latency_mean_ms": average_latency_ms,
        "latency_median_ms": statistics.median(latency_samples_ms),
        "latency_p95_ms": float(np.percentile(latency_samples_ms, 95)),
        "latency_std_ms": statistics.stdev(latency_samples_ms),
        "throughput_images_per_sec": (
            len(sample_images) * 1000 / average_latency_ms
        ),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "measurement_runs": MEASUREMENT_RUNS,
        "iterations_per_run": ITERATIONS_PER_RUN,
        "warmup_iterations": WARMUP_ITERATIONS,
    }


def _evaluate(model, loader, memory_format):
    logits_by_image = []
    labels_by_image = []

    with torch.inference_mode():
        for images, labels in loader:
            images = _prepare_images(images, memory_format)
            outputs = _run_forward(model, images)
            logits_by_image.append(outputs.float().cpu())
            labels_by_image.append(labels.cpu())

    torch.cuda.synchronize()
    return torch.cat(logits_by_image), torch.cat(labels_by_image)


def _run_variant(config, checkpoint, test_loader, sample_images):
    torch.cuda.empty_cache()
    model = _build_model(checkpoint).to(DEVICE)
    model = model.to(memory_format=config["memory_format"])
    if config["execution"] == "compiled":
        torch._dynamo.reset()
        model = torch.compile(model)

    benchmark_images = _prepare_images(sample_images, config["memory_format"])
    performance = _benchmark(model, benchmark_images)
    logits, labels = _evaluate(model, test_loader, config["memory_format"])
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item() * 100

    del model, benchmark_images
    torch.cuda.empty_cache()
    return {
        "name": config["name"],
        "execution": config["execution"],
        "precision": "FP16 autocast",
        "memory_format": (
            "channels_last"
            if config["memory_format"] == torch.channels_last
            else "NCHW"
        ),
        "test_accuracy_pct": accuracy,
        "performance": performance,
        "logits": logits,
        "predictions": predictions,
        "labels": labels,
    }


def _write_reports(report):
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    baseline = report["baseline"]
    optimized = report["optimized"]
    checks = report["checks"]
    perf_rows = []
    for variant in (baseline, optimized):
        performance = variant["performance"]
        perf_rows.append(
            f"| {variant['name']} | {performance['latency_mean_ms']:.3f} | "
            f"{performance['latency_median_ms']:.3f} | "
            f"{performance['throughput_images_per_sec']:.1f} | "
            f"{performance['peak_allocated_mib']:.1f} | "
            f"{performance['peak_reserved_mib']:.1f} |"
        )

    summary = report["comparison"]
    lines = [
        "# ResNet-50 Inference Regression Summary",
        "",
        f"Overall result: **{report['status'].upper()}**",
        "",
        "Baseline: eager FP16/NCHW. Optimized: `torch.compile` FP16/channels-last. "
        "Both use the same checkpoint and ordered test set.",
        "",
        "## Performance",
        "",
        "| Variant | Mean latency (ms) | Median (ms) | Throughput (img/s) | "
        "Peak allocated (MiB) | Peak reserved (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
        *perf_rows,
        "",
        "## Correctness",
        "",
        f"- Test images: {summary['test_images']}",
        f"- Prediction agreement: {summary['prediction_agreement_pct']:.4f}% "
        f"(minimum {checks['prediction_agreement']['threshold_pct']:.2f}%)",
        f"- Accuracy: {baseline['test_accuracy_pct']:.4f}% baseline, "
        f"{optimized['test_accuracy_pct']:.4f}% optimized "
        f"(delta {summary['accuracy_delta_pp']:+.4f} percentage points; "
        f"maximum allowed drop {checks['accuracy_drop']['threshold_pp']:.2f})",
        f"- Absolute logit error: max {summary['max_abs_error']:.8g}, "
        f"mean {summary['mean_abs_error']:.8g}",
        f"- Finite outputs: {checks['finite_outputs']['status']}",
        "",
        "## Regression Gates",
        "",
        f"- Prediction agreement: {checks['prediction_agreement']['status']}",
        f"- Accuracy drop: {checks['accuracy_drop']['status']}",
        f"- Finite logits: {checks['finite_outputs']['status']}",
        "",
        "The JSON report includes per-variant settings, thresholds, metrics, and "
        "individual gate results. A failed gate makes the command exit nonzero.",
        "",
    ]
    REPORT_MARKDOWN.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This regression test requires CUDA.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    _, _, test_loader = get_loaders("data", batch_size=BATCH_SIZE)
    sample_images, _ = next(iter(test_loader))

    baseline = _run_variant(
        BASELINE, checkpoint, test_loader, sample_images
    )
    optimized = _run_variant(
        OPTIMIZED, checkpoint, test_loader, sample_images
    )

    if not torch.equal(baseline["labels"], optimized["labels"]):
        raise RuntimeError("Baseline and optimized evaluation order differed.")

    absolute_errors = (
        baseline["logits"] - optimized["logits"]
    ).abs()
    prediction_agreement_pct = (
        baseline["predictions"] == optimized["predictions"]
    ).float().mean().item() * 100
    accuracy_delta_pp = (
        optimized["test_accuracy_pct"] - baseline["test_accuracy_pct"]
    )
    finite_outputs = bool(
        torch.isfinite(baseline["logits"]).all()
        and torch.isfinite(optimized["logits"]).all()
    )

    checks = {
        "prediction_agreement": {
            "threshold_pct": MIN_PREDICTION_AGREEMENT_PCT,
            "observed_pct": prediction_agreement_pct,
            "status": (
                "pass"
                if prediction_agreement_pct >= MIN_PREDICTION_AGREEMENT_PCT
                else "fail"
            ),
        },
        "accuracy_drop": {
            "threshold_pp": MAX_ACCURACY_DROP_PP,
            "observed_drop_pp": max(0.0, -accuracy_delta_pp),
            "status": (
                "pass"
                if accuracy_delta_pp >= -MAX_ACCURACY_DROP_PP
                else "fail"
            ),
        },
        "finite_outputs": {
            "status": "pass" if finite_outputs else "fail",
        },
    }
    status = (
        "pass"
        if all(check["status"] == "pass" for check in checks.values())
        else "fail"
    )

    report = {
        "schema_version": 1,
        "status": status,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "checkpoint": str(CHECKPOINT_PATH),
        "test_batch_size": BATCH_SIZE,
        "baseline": {
            key: value for key, value in baseline.items()
            if key not in {"logits", "predictions", "labels"}
        },
        "optimized": {
            key: value for key, value in optimized.items()
            if key not in {"logits", "predictions", "labels"}
        },
        "comparison": {
            "test_images": len(baseline["labels"]),
            "prediction_agreement_pct": prediction_agreement_pct,
            "accuracy_delta_pp": accuracy_delta_pp,
            "max_abs_error": absolute_errors.max().item(),
            "mean_abs_error": absolute_errors.mean().item(),
        },
        "checks": checks,
    }

    _write_reports(report)
    print(f"Regression status: {status.upper()}")
    print(
        f"Prediction agreement: {prediction_agreement_pct:.4f}% "
        f"(minimum {MIN_PREDICTION_AGREEMENT_PCT:.2f}%)"
    )
    print(
        f"Accuracy: {baseline['test_accuracy_pct']:.4f}% -> "
        f"{optimized['test_accuracy_pct']:.4f}% "
        f"({accuracy_delta_pp:+.4f} pp)"
    )
    print(
        f"Absolute logit error: max={absolute_errors.max().item():.8g}, "
        f"mean={absolute_errors.mean().item():.8g}"
    )
    print(f"JSON report: {REPORT_JSON}")
    print(f"Markdown summary: {REPORT_MARKDOWN}")

    if status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# Checks eager vs compiled FP16 channels-last ResNet-50 numerical and prediction agreement on the test set.
