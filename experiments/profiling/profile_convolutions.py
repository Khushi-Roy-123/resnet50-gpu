import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from experiments.profiling.profiler import _device_time_us, _tensor_format
from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP_ITERATIONS = 30
PROFILE_ITERATIONS = 10
SEED = 42
RESULTS_PATH = Path("results/compiled_convolution_top10.csv")


def _shape_key(event):
    shapes = getattr(event, "input_shapes", None) or []
    if len(shapes) < 2 or not shapes[0] or not shapes[1]:
        return None
    return tuple(shapes[0]), tuple(shapes[1])


def _capture_convolution_catalog(model, inputs):
    catalog = defaultdict(list)
    handles = []

    def make_hook(name, module):
        def capture(_module, module_inputs, output):
            input_tensor = module_inputs[0]
            weight = module.weight
            catalog[(tuple(input_tensor.shape), tuple(weight.shape))].append({
                "layer_name": name,
                "input_shape": tuple(input_tensor.shape),
                "weight_shape": tuple(weight.shape),
                "output_shape": tuple(output.shape),
                "module_input_dtype": str(input_tensor.dtype),
                "weight_dtype": str(weight.dtype),
                "output_dtype": str(output.dtype),
                "input_memory_format": _tensor_format(input_tensor),
                "output_memory_format": _tensor_format(output),
            })
        return capture

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            handles.append(
                module.register_forward_hook(make_hook(name, module))
            )

    try:
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            model(inputs)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()

    return catalog


def _collect_launch_overhead(profiler):
    launch_events = [
        event for event in profiler.key_averages()
        if event.key.lower().startswith(("cudalaunch", "culaunch"))
    ]
    return {
        "count": sum(event.count for event in launch_events),
        "cpu_time_us": sum(
            event.self_cpu_time_total for event in launch_events
        ),
    }


def _collect_linked_kernels(profiler):
    kernels_by_shape = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    dtypes_by_shape = defaultdict(set)
    for event in profiler.events():
        if event.name != "aten::cudnn_convolution":
            continue
        key = _shape_key(event)
        if key is None:
            continue
        dtypes_by_shape[key].update(
            str(dtype) for dtype in (getattr(event, "input_dtypes", None) or [])
            if dtype not in {"ScalarList", "Scalar"}
        )
        for kernel in event.kernels:
            name = kernel.name
            if "memcpy" in name.lower() or "memset" in name.lower():
                continue
            kernels_by_shape[key][name][0] += float(kernel.duration)
            kernels_by_shape[key][name][1] += 1
    return kernels_by_shape, dtypes_by_shape


def _convolution_rows(profiler, catalog, launch_overhead):
    convolution_events = [
        event
        for event in profiler.key_averages(group_by_input_shape=True)
        if event.key == "aten::cudnn_convolution"
        and _device_time_us(event) > 0
        and _shape_key(event) is not None
    ]
    convolution_events.sort(key=_device_time_us, reverse=True)
    linked_kernels, input_dtypes_by_shape = _collect_linked_kernels(profiler)

    rows = []
    for rank, event in enumerate(convolution_events[:10], start=1):
        key = _shape_key(event)
        layer_records = catalog.get(key, [])
        kernel_records = sorted(
            linked_kernels.get(key, {}).items(),
            key=lambda item: item[1][0],
            reverse=True,
        )
        input_dtypes = sorted(input_dtypes_by_shape.get(key, set()))
        device_time_us = _device_time_us(event)
        cpu_time_us = float(event.self_cpu_time_total)
        rows.append({
            "rank": rank,
            "operation": event.key,
            "call_count": event.count,
            "profiled_iterations": PROFILE_ITERATIONS,
            "batch_size": BATCH_SIZE,
            "input_shape": json.dumps(key[0]),
            "weight_shape": json.dumps(key[1]),
            "output_shapes": json.dumps(sorted({
                record["output_shape"] for record in layer_records
            })),
            "resnet_layer_names": ";".join(sorted({
                record["layer_name"] for record in layer_records
            })),
            "operator_input_dtypes": json.dumps(input_dtypes),
            "module_input_dtypes": json.dumps(sorted({
                record["module_input_dtype"] for record in layer_records
            })),
            "weight_dtypes": json.dumps(sorted({
                record["weight_dtype"] for record in layer_records
            })),
            "output_dtypes": json.dumps(sorted({
                record["output_dtype"] for record in layer_records
            })),
            "memory_formats": json.dumps(sorted({
                f"{record['input_memory_format']}->"
                f"{record['output_memory_format']}"
                for record in layer_records
            })),
            "operator_cuda_time_ms": device_time_us / 1000,
            "operator_cuda_time_per_call_us": device_time_us / event.count,
            "operator_cpu_self_time_ms": cpu_time_us / 1000,
            "operator_cpu_self_time_per_call_us": cpu_time_us / event.count,
            "linked_cuda_kernel_time_ms": sum(
                values[0] for _, values in kernel_records
            ) / 1000,
            "linked_cuda_kernel_count": sum(
                values[1] for _, values in kernel_records
            ),
            "linked_cuda_kernel_names": json.dumps([
                {
                    "name": name,
                    "time_ms": values[0] / 1000,
                    "count": values[1],
                }
                for name, values in kernel_records
            ]),
            "model_cpu_launch_api_time_ms": launch_overhead["cpu_time_us"] / 1000,
            "model_cpu_launch_api_time_per_iteration_ms": (
                launch_overhead["cpu_time_us"] / 1000 / PROFILE_ITERATIONS
            ),
            "model_cpu_launch_api_call_count": launch_overhead["count"],
            "model_cpu_launch_api_calls_per_iteration": (
                launch_overhead["count"] / PROFILE_ITERATIONS
            ),
        })
    return rows


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Convolution profiling requires CUDA.")

    checkpoint = torch.load(
        "results/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)

    generator = torch.Generator().manual_seed(SEED)
    inputs = torch.randn(
        BATCH_SIZE, 3, 224, 224, generator=generator
    ).to(DEVICE).contiguous(memory_format=torch.channels_last)

    convolution_catalog = _capture_convolution_catalog(model, inputs)
    torch._dynamo.reset()
    model = torch.compile(model)

    def forward():
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            return model(inputs)

    print("Warming up and compiling outside the profile window...")
    for _ in range(WARMUP_ITERATIONS):
        forward()
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profiler:
        for _ in range(PROFILE_ITERATIONS):
            forward()
    torch.cuda.synchronize()

    launch_overhead = _collect_launch_overhead(profiler)
    rows = _convolution_rows(profiler, convolution_catalog, launch_overhead)
    if not rows:
        raise RuntimeError(
            "No cuDNN convolution events were captured; check profiler support."
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Compiled ResNet-50 | FP16 autocast | channels-last | "
        f"batch={BATCH_SIZE} | profiled iterations={PROFILE_ITERATIONS}"
    )
    print(
        f"Whole-model CPU launch API time: "
        f"{launch_overhead['cpu_time_us'] / 1000:.3f} ms total, "
        f"{launch_overhead['count']} calls"
    )
    print("Top convolution operations by profiler-attributed CUDA time:")
    for row in rows:
        print(
            f"{row['rank']:2}. {row['operator_cuda_time_ms']:8.3f} ms | "
            f"{row['call_count']:3} calls | "
            f"{row['input_shape']} x {row['weight_shape']} | "
            f"layers: {row['resnet_layer_names']}"
        )
    print(f"\nStructured results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

# Profiles the compiled ResNet-50 model and exports the top 10 convolution operator groups by CUDA time to CSV.
