import copy
import csv
import random
import statistics
from pathlib import Path

import torch

from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
SEED = 42
WARMUP_ITERATIONS = 20
GRAPH_REPLAYS = 100
MEASUREMENT_ROUNDS = 5
RESULTS_PATH = Path("results/conv_shape_benchmark.csv")

CONVOLUTION_CASES = [
    {
        "module": "layer3.0.conv3",
        "input_shape": (16, 256, 14, 14),
        "weight_shape": (1024, 256, 1, 1),
        "output_shape": (16, 1024, 14, 14),
    },
    {
        "module": "layer3.1.conv2",
        "input_shape": (16, 256, 14, 14),
        "weight_shape": (256, 256, 3, 3),
        "output_shape": (16, 256, 14, 14),
    },
    {
        "module": "layer2.1.conv2",
        "input_shape": (16, 128, 28, 28),
        "weight_shape": (128, 128, 3, 3),
        "output_shape": (16, 128, 28, 28),
    },
]

PRECISIONS = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}
LAYOUTS = {
    "nchw": torch.contiguous_format,
    "channels_last": torch.channels_last,
}


def _assert_close(actual, expected, precision, description):
    tolerances = {
        "fp32": (2e-4, 2e-4),
        "fp16": (5e-3, 5e-3),
    }
    rtol, atol = tolerances[precision]
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=rtol,
        atol=atol,
        msg=lambda message: f"{description} failed numerical check: {message}",
    )
    return (actual.float() - expected.float()).abs().max().item()


def _cuda_graph_benchmark(forward):
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())

    with torch.inference_mode():
        with torch.cuda.stream(warmup_stream):
            for _ in range(WARMUP_ITERATIONS):
                forward()

        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = forward()

    torch.cuda.synchronize()

    round_latencies_ms = []
    for _ in range(MEASUREMENT_ROUNDS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(GRAPH_REPLAYS):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        round_latencies_ms.append(
            start.elapsed_time(end) / GRAPH_REPLAYS
        )

    return graph, graph_output, round_latencies_ms


def _make_reference(module, base_input, memory_format):
    reference_module = copy.deepcopy(module).to(
        device=DEVICE,
        dtype=torch.float32,
        memory_format=memory_format,
    ).eval()
    reference_input = base_input.to(
        device=DEVICE,
        dtype=torch.float32,
    ).contiguous(memory_format=memory_format)
    with torch.inference_mode():
        reference = reference_module(reference_input)
    torch.cuda.synchronize()
    return reference


def _benchmark_configuration(
    module,
    base_input,
    expected,
    precision_name,
    dtype,
    layout_name,
    memory_format,
    compiled,
):
    convolution = copy.deepcopy(module).to(
        device=DEVICE,
        dtype=dtype,
        memory_format=memory_format,
    ).eval()
    inputs = base_input.to(device=DEVICE, dtype=dtype).contiguous(
        memory_format=memory_format
    )

    if compiled:
        torch._dynamo.reset()
        convolution = torch.compile(convolution)

    def forward():
        return convolution(inputs)

    with torch.inference_mode():
        actual = forward()
    torch.cuda.synchronize()
    max_abs_error = _assert_close(
        actual,
        expected,
        precision_name,
        f"{precision_name}/{layout_name}/compiled={compiled}",
    )
    del actual

    graph, graph_output, round_latencies_ms = _cuda_graph_benchmark(forward)
    graph_error = _assert_close(
        graph_output,
        expected,
        precision_name,
        f"CUDA Graph {precision_name}/{layout_name}/compiled={compiled}",
    )

    result = {
        "precision": precision_name,
        "layout": layout_name,
        "execution": "compiled" if compiled else "eager",
        "latency_mean_ms": statistics.mean(round_latencies_ms),
        "latency_median_ms": statistics.median(round_latencies_ms),
        "latency_std_ms": statistics.stdev(round_latencies_ms),
        "max_abs_error": max(max_abs_error, graph_error),
        "correctness": "pass",
    }

    del graph, graph_output, convolution, inputs
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    checkpoint = torch.load(
        "results/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    modules = dict(model.named_modules())

    results = []
    rng = random.Random(SEED)

    print("CUDA Graph convolution benchmark")
    print(
        f"Device: {torch.cuda.get_device_name()} | batch size: {BATCH_SIZE} | "
        f"warmup: {WARMUP_ITERATIONS} | replays/round: {GRAPH_REPLAYS} | "
        f"rounds: {MEASUREMENT_ROUNDS}"
    )

    for case_index, case in enumerate(CONVOLUTION_CASES):
        module = modules[case["module"]]
        if tuple(module.weight.shape) != case["weight_shape"]:
            raise RuntimeError(
                f"Unexpected weight shape for {case['module']}: "
                f"{tuple(module.weight.shape)}"
            )

        generator = torch.Generator().manual_seed(SEED + case_index)
        base_input = torch.randn(
            case["input_shape"],
            generator=generator,
            dtype=torch.float32,
        )
        print(
            f"\n{case['module']}: input={case['input_shape']} "
            f"weight={case['weight_shape']} output={case['output_shape']} "
            f"stride={module.stride} padding={module.padding}"
        )

        references = {
            layout_name: _make_reference(module, base_input, memory_format)
            for layout_name, memory_format in LAYOUTS.items()
        }

        configurations = [
            (precision_name, dtype, layout_name, memory_format, compiled)
            for precision_name, dtype in PRECISIONS.items()
            for layout_name, memory_format in LAYOUTS.items()
            for compiled in (False, True)
        ]
        rng.shuffle(configurations)

        for precision_name, dtype, layout_name, memory_format, compiled in configurations:
            result = _benchmark_configuration(
                module,
                base_input,
                references[layout_name],
                precision_name,
                dtype,
                layout_name,
                memory_format,
                compiled,
            )
            row = {
                "module": case["module"],
                "input_shape": str(case["input_shape"]),
                "weight_shape": str(case["weight_shape"]),
                "output_shape": str(case["output_shape"]),
                "stride": str(module.stride),
                "padding": str(module.padding),
                "seed": SEED + case_index,
                "cuda_device": torch.cuda.get_device_name(),
                "torch_version": torch.__version__,
                "graph_replays_per_round": GRAPH_REPLAYS,
                "measurement_rounds": MEASUREMENT_ROUNDS,
                **result,
            }
            results.append(row)
            print(
                f"  {result['precision']:4} {result['layout']:13} "
                f"{result['execution']:8} "
                f"median={result['latency_median_ms']:.4f} ms "
                f"mean={result['latency_mean_ms']:.4f} ms "
                f"std={result['latency_std_ms']:.4f} ms "
                f"max_abs_error={result['max_abs_error']:.3e} "
                f"{result['correctness']}"
            )

        del references, base_input

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0])
    with RESULTS_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nAll numerical checks passed. Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

# Microbenchmarks three representative profiled convolution shapes across FP32, FP16, memory layouts, and torch.compile.
