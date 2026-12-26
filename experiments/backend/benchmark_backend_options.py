grep -nE "RAW_RESULTS|SUMMARY|REPORT|OUTPUT|to_csv|write_text|write_text" src/benchmarking/final_benchmark.pygrep -nE "RAW_RESULTS|SUMMARY|REPORT|OUTPUT|to_csv|write_text|write_text" src/benchmarking/final_benchmark.pyimport copy
import csv
import statistics
from pathlib import Path

import numpy as np
import torch

from src.data import get_loaders
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP_ITERATIONS = 20
MEASUREMENT_RUNS = 3
ITERATIONS_PER_RUN = 50
ACCURACY_TOLERANCE_PP = 0.2
RESULTS_PATH = Path("results/backend_options_benchmark.csv")

CONFIGURATIONS = [
    {
        "name": "baseline_fp32_nchw_eager",
        "factor": "baseline",
        "cudnn_benchmark": False,
        "tf32": False,
        "channels_last": False,
        "compile_mode": None,
    },
    {
        "name": "cudnn_benchmark",
        "factor": "cuDNN benchmark enabled",
        "cudnn_benchmark": True,
        "tf32": False,
        "channels_last": False,
        "compile_mode": None,
    },
    {
        "name": "tf32",
        "factor": "TF32 enabled",
        "cudnn_benchmark": False,
        "tf32": True,
        "channels_last": False,
        "compile_mode": None,
    },
    {
        "name": "channels_last",
        "factor": "channels-last enabled",
        "cudnn_benchmark": False,
        "tf32": False,
        "channels_last": True,
        "compile_mode": None,
    },
    {
        "name": "compile_default",
        "factor": "torch.compile default",
        "cudnn_benchmark": False,
        "tf32": False,
        "channels_last": False,
        "compile_mode": "default",
    },
    {
        "name": "compile_reduce_overhead",
        "factor": "torch.compile reduce-overhead",
        "cudnn_benchmark": False,
        "tf32": False,
        "channels_last": False,
        "compile_mode": "reduce-overhead",
    },
    {
        "name": "compile_max_autotune",
        "factor": "torch.compile max-autotune",
        "cudnn_benchmark": False,
        "tf32": False,
        "channels_last": False,
        "compile_mode": "max-autotune",
    },
]


def _apply_backend_settings(config):
    torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
    torch.backends.cudnn.allow_tf32 = config["tf32"]
    torch.backends.cuda.matmul.allow_tf32 = config["tf32"]


def _make_model(base_model, config):
    model = copy.deepcopy(base_model).to(DEVICE).eval()
    if config["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    if config["compile_mode"] is not None:
        torch._dynamo.reset()
        model = torch.compile(model, mode=config["compile_mode"])
    return model


def _prepare_images(images, channels_last):
    images = images.to(DEVICE, non_blocking=True)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def _benchmark_latency(model, images):
    def forward():
        return model(images)

    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    latencies_ms = []
    with torch.inference_mode():
        for _ in range(MEASUREMENT_RUNS):
            run_latencies = []
            for _ in range(ITERATIONS_PER_RUN):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward()
                end.record()
                run_latencies.append((start, end))

            torch.cuda.synchronize()
            latencies_ms.extend(
                start.elapsed_time(end)
                for start, end in run_latencies
            )

    peak_memory_mb = torch.cuda.max_memory_allocated() / 1024**2
    average_latency_ms = statistics.mean(latencies_ms)
    return {
        "latency_mean_ms": average_latency_ms,
        "latency_median_ms": statistics.median(latencies_ms),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "latency_std_ms": statistics.stdev(latencies_ms),
        "throughput_images_per_sec": BATCH_SIZE * 1000 / average_latency_ms,
        "peak_memory_mb": peak_memory_mb,
    }


def _evaluate_accuracy(model, test_loader, channels_last):
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            images = _prepare_images(images, channels_last)
            labels = labels.to(DEVICE, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
    torch.cuda.synchronize()
    return 100 * correct / total


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    _, _, test_loader = get_loaders("data", batch_size=BATCH_SIZE)
    benchmark_images, _ = next(iter(test_loader))

    checkpoint = torch.load(
        "results/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    base_model = get_model(len(checkpoint["classes"]))
    base_model.load_state_dict(checkpoint["model_state_dict"])
    base_model.eval()

    rows = []
    baseline_accuracy = None
    baseline_logits = None

    print("ResNet-50 backend configuration ablation")
    print(
        f"GPU: {torch.cuda.get_device_name()} | batch: {BATCH_SIZE} | "
        f"warmup: {WARMUP_ITERATIONS} | runs: {MEASUREMENT_RUNS} x "
        f"{ITERATIONS_PER_RUN} iterations"
    )

    for config in CONFIGURATIONS:
        _apply_backend_settings(config)
        model = _make_model(base_model, config)
        images = _prepare_images(
            benchmark_images,
            config["channels_last"],
        )

        with torch.inference_mode():
            logits = model(images)
        torch.cuda.synchronize()

        if baseline_logits is None:
            baseline_logits = logits.detach().float().clone()
        max_logit_error = (
            logits.float() - baseline_logits
        ).abs().max().item()
        del logits

        latency_results = _benchmark_latency(model, images)
        accuracy = _evaluate_accuracy(
            model,
            test_loader,
            config["channels_last"],
        )
        if baseline_accuracy is None:
            baseline_accuracy = accuracy

        accuracy_delta_pp = accuracy - baseline_accuracy
        accuracy_status = (
            "pass"
            if accuracy_delta_pp >= -ACCURACY_TOLERANCE_PP
            else "review"
        )
        row = {
            "name": config["name"],
            "factor": config["factor"],
            "dtype": "float32",
            "layout": "channels_last" if config["channels_last"] else "nchw",
            "cudnn_benchmark": config["cudnn_benchmark"],
            "tf32": config["tf32"],
            "compile_mode": config["compile_mode"] or "eager",
            **latency_results,
            "test_accuracy_pct": accuracy,
            "accuracy_delta_pp": accuracy_delta_pp,
            "accuracy_status": accuracy_status,
            "max_logit_abs_error_vs_baseline": max_logit_error,
            "cuda_device": torch.cuda.get_device_name(),
            "torch_version": torch.__version__,
        }
        rows.append(row)

        print(
            f"{config['name']:30} "
            f"latency={row['latency_median_ms']:.3f} ms "
            f"throughput={row['throughput_images_per_sec']:.1f} img/s "
            f"memory={row['peak_memory_mb']:.1f} MiB "
            f"test_acc={accuracy:.2f}% ({accuracy_delta_pp:+.2f} pp) "
            f"logit_max_error={max_logit_error:.3e} {accuracy_status}"
        )

        if config["name"] == "baseline_fp32_nchw_eager":
            baseline_logits = baseline_logits.to(torch.float32)

        del model, images
        torch.cuda.empty_cache()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to {RESULTS_PATH}")
    print(
        "Accuracy status allows at most "
        f"{ACCURACY_TOLERANCE_PP:.1f} percentage-point drop from baseline."
    )


if __name__ == "__main__":
    main()