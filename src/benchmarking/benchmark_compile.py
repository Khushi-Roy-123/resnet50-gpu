
import csv
import statistics
from pathlib import Path

import torch
from torch.amp import autocast
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 30
ITERATIONS = 100
RUNS = 5
SEED = 42
RESULTS_PATH = Path("results/compile_benchmark_runs.csv")
SUMMARY_PATH = Path("results/compile_benchmark_summary.csv")

checkpoint = torch.load(
    "results/best_model.pth",
    map_location=DEVICE,
    weights_only=False
)

generator = torch.Generator().manual_seed(SEED)
inputs = torch.randn(
    BATCH_SIZE, 3, 224, 224,
    generator=generator
).to(DEVICE).contiguous(memory_format=torch.channels_last)


def load_model(compile_model=False):
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE).eval()
    model = model.to(memory_format=torch.channels_last)

    if compile_model:
        torch._dynamo.reset()
        model = torch.compile(model)

    return model


def benchmark(compile_model):
    torch.cuda.empty_cache()

    model = load_model(compile_model)

    def forward():
        with torch.inference_mode():
            with autocast("cuda", dtype=torch.float16):
                return model(inputs)

    print("Warming up; compilation and CUDA Graph capture are untimed...")

    for _ in range(WARMUP):
        forward()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = forward()
    torch.cuda.synchronize()

    times = []
    for _ in range(ITERATIONS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        times.append((start, end))

    torch.cuda.synchronize()

    latency_samples = [start.elapsed_time(end) for start, end in times]
    peak_allocated_mib = torch.cuda.max_memory_allocated() / 1024**2
    peak_reserved_mib = torch.cuda.max_memory_reserved() / 1024**2

    del graph_output, graph, model
    return latency_samples, peak_allocated_mib, peak_reserved_mib


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    raw_rows = []
    summary_rows = []
    for compiled in [False, True]:
        mode = "compiled" if compiled else "eager"
        all_latencies = []
        run_mean_latencies = []
        run_allocated_mib = []
        run_reserved_mib = []

        print(f"\nMode: {mode}")
        for run in range(1, RUNS + 1):
            print(f"Run {run}/{RUNS}")
            latencies, allocated_mib, reserved_mib = benchmark(compiled)
            all_latencies.extend(latencies)
            run_mean_latencies.append(statistics.mean(latencies))
            run_allocated_mib.append(allocated_mib)
            run_reserved_mib.append(reserved_mib)

            for iteration, latency_ms in enumerate(latencies, start=1):
                raw_rows.append({
                    "mode": mode,
                    "run": run,
                    "iteration": iteration,
                    "batch_size": BATCH_SIZE,
                    "latency_ms": latency_ms,
                    "throughput_images_per_sec": BATCH_SIZE * 1000 / latency_ms,
                    "peak_allocated_mib": allocated_mib,
                    "peak_reserved_mib": reserved_mib,
                })

        average_latency_ms = statistics.mean(all_latencies)
        summary = {
            "mode": mode,
            "runs": RUNS,
            "iterations_per_run": ITERATIONS,
            "batch_size": BATCH_SIZE,
            "latency_mean_ms": average_latency_ms,
            "latency_median_ms": statistics.median(all_latencies),
            "latency_p95_ms": float(torch.tensor(all_latencies).quantile(0.95)),
            "latency_std_ms": statistics.stdev(all_latencies),
            "run_mean_latency_mean_ms": statistics.mean(run_mean_latencies),
            "run_mean_latency_std_ms": statistics.stdev(run_mean_latencies),
            "throughput_images_per_sec": BATCH_SIZE * 1000 / average_latency_ms,
            "peak_allocated_mean_mib": statistics.mean(run_allocated_mib),
            "peak_allocated_std_mib": statistics.stdev(run_allocated_mib),
            "peak_reserved_mean_mib": statistics.mean(run_reserved_mib),
            "peak_reserved_std_mib": statistics.stdev(run_reserved_mib),
        }
        summary_rows.append(summary)
        print(
            f"mean={summary['latency_mean_ms']:.3f} ms | "
            f"median={summary['latency_median_ms']:.3f} ms | "
            f"p95={summary['latency_p95_ms']:.3f} ms | "
            f"throughput={summary['throughput_images_per_sec']:.2f} img/s | "
            f"peak allocated={summary['peak_allocated_mean_mib']:.2f} MiB | "
            f"peak reserved={summary['peak_reserved_mean_mib']:.2f} MiB"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="") as csv_file:
        fieldnames = list(raw_rows[0])
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    with SUMMARY_PATH.open("w", newline="") as csv_file:
        fieldnames = list(summary_rows[0])
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nRaw per-replay results saved to {RESULTS_PATH}")
    print(f"Summary statistics saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
