
import torch
import triton
import statistics
from pathlib import Path
from torch.utils.cpp_extension import load

root = Path(__file__).resolve().parents[2]

module = load(
    name="residual_relu_cuda_v2",
    sources=[
        str(root / "src/cuda/residual_relu.cpp"),
        str(root / "src/cuda/residual_relu.cu"),
    ],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

shapes = [
    (16, 256, 56, 56),
    (16, 512, 28, 28),
    (16, 1024, 14, 14),
    (16, 2048, 7, 7),
]

for shape in shapes:
    a = torch.randn(shape, device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    a = a.contiguous(memory_format=torch.channels_last)
    b = b.contiguous(memory_format=torch.channels_last)
    out = torch.empty_like(a)

    functions = {
        "Scalar": lambda: module.residual_relu(a, b, out),
        "Half2": lambda: module.residual_relu_half2(a, b, out),
    }

    results = {}

    for name, fn in functions.items():
        fn()
        torch.cuda.synchronize()

        timings = [
            triton.testing.do_bench_cudagraph(fn, rep=100)
            for _ in range(5)
        ]

        results[name] = statistics.median(timings)

    scalar = results["Scalar"]
    half2 = results["Half2"]

    print(f"\nShape: {shape}")
    print(f"Scalar: {scalar * 1000:.2f} us")
    print(f"Half2:  {half2 * 1000:.2f} us")
    print(f"Speedup: {scalar / half2:.3f}x")
