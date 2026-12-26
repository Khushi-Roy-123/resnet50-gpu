import copy
import csv
import random
import statistics
from pathlib import Path

import numpy as np
import torch

from src.models.resnet import get_model

DEVICE = "cuda"
CHECKPOINT_PATH = Path("results/best_model.pth")
LAYER_NAMES = tuple(f"layer3.{index}.conv2" for index in range(1, 6))
BATCH_SIZE = 16
INPUT_SHAPE = (16, 256, 14, 14)
EXPECTED_WEIGHT_SHAPE = (256, 256, 3, 3)
WARMUP_ITERATIONS = 20
GRAPH_REPLAYS = 100
INDEPENDENT_RUNS = 5
SEED = 42
RTOL = 5e-3
ATOL = 5e-3
RAW_RESULTS_PATH = Path("results/conv_layer_benchmark_runs.csv")
SUMMARY_PATH = Path("results/conv_layer_benchmark_summary.csv")

LAYOUTS = {
    "nchw": torch.contiguous_format,
    "channels_last": torch.channels_last,
}
EXECUTIONS = ("eager", "compiled")
CUDNN_BENCHMARK_MODES = (False, True)


def _build_reference(module, canonical_input):
    torch.backends.cudnn.benchmark = False
    reference_module = copy.deepcopy(module).to(DEVICE).eval().to(
        memory_format=torch.contiguous_format
    )
    reference_input = canonical_input.to(DEVICE).contiguous(
        memory_format=torch.contiguous_format
    )
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.float16
    ):
        reference = reference_module(reference_input)
    torch.cuda.synchronize()
    return reference


def _assert_numerically_close(actual, expected, description):
    torch.testing.assert_close(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL,
        msg=lambda message: f"{description} failed: {message}",
    )
    return (actual.float() - expected.float()).abs().max().item()


def _build_configuration(
    source_module,
    canonical_input,
    memory_format,
    execution,
    cudnn_benchmark,
):
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.cuda.empty_cache()

    module = copy.deepcopy(source_module).to(DEVICE).eval().to(
        memory_format=memory_format
    )
    inputs = canonical_input.to(DEVICE).contiguous(
        memory_format=memory_format
    )

    if execution == "compiled":
        torch._dynamo.reset()
        module = torch.compile(module)
    return module, inputs


def _benchmark_run(
    module,
    inputs,
    reference,
    layout_name,
    execution,
    cudnn_benchmark,
):

    def forward():
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            return module(inputs)

    with torch.inference_mode():
        output = forward()
    torch.cuda.synchronize()
    max_error = _assert_numerically_close(
        output,
        reference,
        f"{execution}/{layout_name}/cudnn_benchmark={cudnn_benchmark}",
    )
    del output

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(WARMUP_ITERATIONS):
            forward()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        graph_output = forward()
    graph.replay()
    torch.cuda.synchronize()
    max_error = max(
        max_error,
        _assert_numerically_close(
            graph_output,
            reference,
            f"CUDA Graph {execution}/{layout_name}/"
            f"cudnn_benchmark={cudnn_benchmark}",
        ),
    )

    timing_events = []
    for _ in range(GRAPH_REPLAYS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        timing_events.append((start, end))
    torch.cuda.synchronize()
    latency_samples_ms = [
        start.elapsed_time(end) for start, end in timing_events
    ]

    del graph_output, graph, module, inputs
    torch.cuda.empty_cache()
    return latency_samples_ms, max_error


def _configurations():
    configurations = [
        (execution, cudnn_benchmark, layout_name, memory_format)
        for execution in EXECUTIONS
        for cudnn_benchmark in CUDNN_BENCHMARK_MODES
        for layout_name, memory_format in LAYOUTS.items()
    ]
    random.Random(SEED).shuffle(configurations)
    return configurations


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This convolution benchmark requires CUDA.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    modules = dict(model.named_modules())
    original_cudnn_benchmark = torch.backends.cudnn.benchmark

    generator = torch.Generator().manual_seed(SEED)
    canonical_input = torch.randn(
        INPUT_SHAPE,
        generator=generator,
        dtype=torch.float16,
    )

    print(
        f"Device: {torch.cuda.get_device_name()} | FP16 autocast | "
        f"warmup={WARMUP_ITERATIONS} | graph replays/run={GRAPH_REPLAYS} | "
        f"independent runs={INDEPENDENT_RUNS}"
    )

    try:
        raw_rows = []
        summary_rows = []

        for layer_name in LAYER_NAMES:
            if layer_name not in modules:
                raise RuntimeError(f"Model does not contain {layer_name}.")
            source_module = modules[layer_name]
            if tuple(source_module.weight.shape) != EXPECTED_WEIGHT_SHAPE:
                raise RuntimeError(
                    f"Unexpected weight shape for {layer_name}: "
                    f"{tuple(source_module.weight.shape)}"
                )
            print(
                f"\nLayer: {layer_name} | input={INPUT_SHAPE} | "
                f"weights={tuple(source_module.weight.shape)} | "
                f"stride={source_module.stride} | padding={source_module.padding} | "
                f"dilation={source_module.dilation} | groups={source_module.groups}"
            )
            reference = _build_reference(source_module, canonical_input)

            for execution, cudnn_benchmark, layout_name, memory_format in _configurations():
                module, inputs = _build_configuration(
                    source_module,
                    canonical_input,
                    memory_format,
                    execution,
                    cudnn_benchmark,
                )
                latencies_ms = []
                run_mean_latencies = []
                max_abs_error = 0.0

                for run in range(1, INDEPENDENT_RUNS + 1):
                    run_latencies, run_error = _benchmark_run(
                        module,
                        inputs,
                        reference,
                        layout_name,
                        execution,
                        cudnn_benchmark,
                    )
                    latencies_ms.extend(run_latencies)
                    run_mean_latencies.append(statistics.mean(run_latencies))
                    max_abs_error = max(max_abs_error, run_error)

                    for replay, latency_ms in enumerate(run_latencies, start=1):
                        raw_rows.append({
                            "layer": layer_name,
                            "execution": execution,
                            "cudnn_benchmark": cudnn_benchmark,
                            "layout": layout_name,
                            "run": run,
                            "replay": replay,
                            "latency_ms": latency_ms,
                            "throughput_images_per_sec": (
                                BATCH_SIZE * 1000 / latency_ms
                            ),
                        })

                mean_latency_ms = statistics.mean(latencies_ms)
                summary = {
                    "layer": layer_name,
                    "input_shape": str(INPUT_SHAPE),
                    "weight_shape": str(tuple(source_module.weight.shape)),
                    "stride": str(source_module.stride),
                    "padding": str(source_module.padding),
                    "dilation": str(source_module.dilation),
                    "groups": source_module.groups,
                    "precision": "FP16 autocast; FP32 checkpoint weights",
                    "execution": execution,
                    "cudnn_benchmark": cudnn_benchmark,
                    "layout": layout_name,
                    "independent_runs": INDEPENDENT_RUNS,
                    "graph_replays_per_run": GRAPH_REPLAYS,
                    "warmup_iterations": WARMUP_ITERATIONS,
                    "latency_mean_ms": mean_latency_ms,
                    "latency_median_ms": statistics.median(latencies_ms),
                    "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
                    "latency_std_ms": statistics.stdev(latencies_ms),
                    "run_mean_latency_std_ms": statistics.stdev(run_mean_latencies),
                    "throughput_images_per_sec": BATCH_SIZE * 1000 / mean_latency_ms,
                    "max_abs_error_vs_eager_fp16_nchw": max_abs_error,
                    "correctness": "pass",
                    "cuda_device": torch.cuda.get_device_name(),
                    "torch_version": torch.__version__,
                }
                summary_rows.append(summary)
                print(
                    f"{execution:8} cudnn_benchmark={str(cudnn_benchmark):5} "
                    f"{layout_name:13} mean={summary['latency_mean_ms']:.4f} ms "
                    f"median={summary['latency_median_ms']:.4f} ms "
                    f"p95={summary['latency_p95_ms']:.4f} ms "
                    f"throughput={summary['throughput_images_per_sec']:.1f} img/s "
                    f"max_error={max_abs_error:.3e}"
                )
                del module, inputs

        RAW_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RAW_RESULTS_PATH.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(raw_rows[0]))
            writer.writeheader()
            writer.writerows(raw_rows)

        with SUMMARY_PATH.open("w", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=list(summary_rows[0]),
            )
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"\nRaw replay data: {RAW_RESULTS_PATH}")
        print(f"Configuration summary: {SUMMARY_PATH}")
    finally:
        torch.backends.cudnn.benchmark = original_cudnn_benchmark


if __name__ == "__main__":
    main()

# Microbenchmarks repeated layer3.1.conv2-layer3.5.conv2 convolutions in isolation using CUDA Graphs.
