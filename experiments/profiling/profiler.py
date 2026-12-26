from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.models.resnet import get_model

DEVICE = "cuda"
BATCH_SIZE = 16
WARMUP = 30
PROFILE_ITERATIONS = 10
SEED = 42


def _tensor_format(tensor):
    if tensor.ndim == 4 and tensor.is_contiguous(
        memory_format=torch.channels_last
    ):
        return "channels_last"
    if tensor.is_contiguous():
        return "contiguous"
    return "non_contiguous"


def _device_time_us(event):
    return float(getattr(
        event,
        "self_device_time_total",
        getattr(event, "self_cuda_time_total", 0.0)
    ) or 0.0)


def _format_operator_rows(events, include_shapes=False, limit=25):
    lines = []
    for event in events[:limit]:
        shape_text = str(getattr(event, "input_shapes", ""))
        if len(shape_text) > 100:
            shape_text = shape_text[:97] + "..."
        row = (
            f"{event.key[:38]:38} {event.count:>6} "
            f"{event.self_cpu_time_total / 1000:>12.3f} "
            f"{_device_time_us(event) / 1000:>12.3f}"
        )
        if include_shapes:
            row += f"  {shape_text}"
        lines.append(row)
    return lines


def _capture_convolution_shapes(model, inputs):
    shapes = []
    handles = []

    def make_hook(name):
        def capture(_module, module_inputs, output):
            input_tensor = module_inputs[0]
            shapes.append(
                f"{name}: {tuple(input_tensor.shape)} -> {tuple(output.shape)} "
                f"| input={input_tensor.dtype}/{_tensor_format(input_tensor)} "
                f"output={output.dtype}/{_tensor_format(output)}"
            )
        return capture

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(make_hook(name)))

    try:
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            output = model(inputs)
        output_metadata = (tuple(output.shape), output.dtype)
    finally:
        for handle in handles:
            handle.remove()

    return shapes, output_metadata


def _make_report(prof, mode, inputs, output_metadata, convolution_shapes):
    shaped_events = list(prof.key_averages(group_by_input_shape=True))
    convolution_events = sorted(
        [
            event for event in shaped_events
            if event.key.lower().startswith("aten::")
            and "conv" in event.key.lower()
            and _device_time_us(event) > 0
        ],
        key=_device_time_us,
        reverse=True
    )
    device_events = sorted(
        [event for event in shaped_events if _device_time_us(event) > 0],
        key=_device_time_us,
        reverse=True
    )
    cpu_events = sorted(
        prof.key_averages(),
        key=lambda event: event.self_cpu_time_total,
        reverse=True
    )

    launches = [
        event for event in prof.key_averages()
        if event.key.lower().startswith(("cudalaunch", "culaunch"))
    ]
    launch_cpu_us = sum(event.self_cpu_time_total for event in launches)

    kernels = defaultdict(lambda: [0.0, 0])
    for event in prof.events():
        if getattr(event, "activity_type", "") != "kernel":
            continue
        name = event.name
        kernels[name][0] += float(event.device_time_total or 0.0)
        kernels[name][1] += 1
    top_kernels = sorted(kernels.items(), key=lambda item: item[1][0], reverse=True)
    kernel_total_us = sum(times[0] for times in kernels.values())

    lines = [
        f"ResNet-50 PyTorch Profiler Report ({mode})",
        "=" * 72,
        f"Device: {DEVICE} | batch size: {BATCH_SIZE} | seed: {SEED}",
        f"Input: {tuple(inputs.shape)} | dtype: {inputs.dtype} | "
        f"memory format: {_tensor_format(inputs)}",
        "Autocast: float16 | model parameters: float32",
        f"Output: {output_metadata[0]} | dtype: {output_metadata[1]}",
        f"Warmup: {WARMUP} iterations | profiled: {PROFILE_ITERATIONS} iterations",
        "",
        "Convolution operators, ranked by self CUDA device time",
        "Operation                              Count  CPU self (ms)  GPU self (ms)  Input shapes",
    ]
    lines.extend(_format_operator_rows(convolution_events, include_shapes=True))
    if not convolution_events:
        lines.append("No shape-attributed convolution operators were exposed.")

    lines.extend([
        "",
        "Convolution module input/output shape catalog (untimed pass)",
        *convolution_shapes,
        "",
        "Top operators by self CUDA device time",
        "Operation                              Count  CPU self (ms)  GPU self (ms)",
    ])
    lines.extend(_format_operator_rows(device_events))

    lines.extend([
        "",
        "Top operators by self CPU time",
        "Operation                              Count  CPU self (ms)  GPU self (ms)",
    ])
    lines.extend(_format_operator_rows(cpu_events))

    lines.extend([
        "",
        "CPU CUDA launch API events",
        f"Total host launch API time: {launch_cpu_us / 1000:.3f} ms",
    ])
    if launches:
        for event in launches:
            lines.append(
                f"{event.key}: count={event.count}, "
                f"CPU self={event.self_cpu_time_total / 1000:.3f} ms"
            )
    else:
        lines.append("No launch API events were exposed by this profiler run.")

    lines.extend([
        "",
        "CUDA kernel execution events (top 25 by device time)",
        f"Total CUDA kernel event time: {kernel_total_us / 1000:.3f} ms",
    ])
    for name, (time_us, count) in top_kernels[:25]:
        lines.append(f"{time_us / 1000:>10.3f} ms | {count:>4} | {name}")

    lines.extend([
        "",
        "Timing note: CPU launch API time is host-side work; CUDA kernel time is",
        "device execution. They may overlap and should not be added as wall time.",
        "Operator tables use profiler self times and may differ from end-to-end latency.",
    ])
    return "\n".join(lines) + "\n"


def run_profile(compiled=False):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch Profiler workflow requires CUDA.")

    checkpoint = torch.load(
        "results/best_model.pth",
        map_location="cpu",
        weights_only=False
    )
    model = get_model(len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE).eval().to(memory_format=torch.channels_last)

    generator = torch.Generator().manual_seed(SEED)
    inputs = torch.randn(
        BATCH_SIZE, 3, 224, 224, generator=generator
    ).to(DEVICE).contiguous(memory_format=torch.channels_last)

    convolution_shapes, output_metadata = _capture_convolution_shapes(
        model, inputs
    )
    if compiled:
        model = torch.compile(model)

    def forward():
        with torch.autocast("cuda", dtype=torch.float16):
            return model(inputs)

    print("Warming up model; compilation is excluded from the profile window...")
    with torch.inference_mode():
        for _ in range(WARMUP):
            forward()
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True
    ) as prof:
        with torch.inference_mode():
            for _ in range(PROFILE_ITERATIONS):
                with record_function("ResNet50_Inference"):
                    forward()

    torch.cuda.synchronize()

    suffix = "_compiled" if compiled else ""
    report_path = Path(f"results/profile{suffix}_report.txt")
    trace_path = Path(f"results/profile{suffix}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = _make_report(
        prof,
        "compiled" if compiled else "eager",
        inputs,
        output_metadata,
        convolution_shapes
    )
    report_path.write_text(report, encoding="utf-8")
    prof.export_chrome_trace(str(trace_path))

    print(report)
    print(f"Readable report saved to {report_path}")
    print(f"Chrome trace saved to {trace_path}")


if __name__ == "__main__":
    run_profile()

# Shared PyTorch Profiler utility for inspecting eager or compiled ResNet-50 operators, shapes, and CUDA kernels.
