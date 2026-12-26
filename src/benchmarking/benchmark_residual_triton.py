import torch
import triton
import triton.language as tl
import triton.testing
import statistics
from pathlib import Path
from torch.utils.cpp_extension import load


DEVICE = "cuda"
DTYPE = torch.float16
BLOCK_SIZE = 1024

root = Path(__file__).resolve().parents[2]

cuda_module = load(
    name="residual_relu_cuda_v2",
    sources=[
        str(root / "src/cuda/residual_relu.cpp"),
        str(root / "src/cuda/residual_relu.cu"),
    ],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


@triton.jit
def residual_relu_kernel(
    A, B, C,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N

    a = tl.load(A + offsets, mask=mask, other=0)
    b = tl.load(B + offsets, mask=mask, other=0)

    result = tl.maximum(a + b, 0)
    tl.store(C + offsets, result, mask=mask)


def eager_residual(a, b, out):
    torch.add(a, b, out=out)
    out.relu_()
    return out


def triton_residual(a, b, out):
    n = a.numel()

    residual_relu_kernel[(triton.cdiv(n, BLOCK_SIZE),)](
        a, b, out, n, BLOCK_SIZE
    )

    return out


def cuda_scalar(a, b, out):
    return cuda_module.residual_relu(a, b, out)


def cuda_half2(a, b, out):
    return cuda_module.residual_relu_half2(a, b, out)


def benchmark(fn, a, b, out):
    fn(a, b, out)
    torch.cuda.synchronize()

    timings = [
        triton.testing.do_bench_cudagraph(
            lambda: fn(a, b, out),
            rep=100
        )
        for _ in range(5)
    ]

    return statistics.median(timings)


def main():

    shapes = [
        (16, 256, 56, 56),
        (16, 512, 28, 28),
        (16, 1024, 14, 14),
        (16, 2048, 7, 7),
    ]

    compiled_residual = torch.compile(eager_residual)

    implementations = {
        "PyTorch eager": eager_residual,
        "PyTorch compile": compiled_residual,
        "Triton": triton_residual,
        "CUDA scalar": cuda_scalar,
        "CUDA Half2": cuda_half2,
    }

    print("\n===== UNIFIED RESIDUAL + RELU BENCHMARK =====")

    for shape in shapes:

        print(f"\n{'=' * 55}")
        print(f"Shape: {shape}")

        a = torch.randn(
            shape, device=DEVICE, dtype=DTYPE
        ).contiguous(memory_format=torch.channels_last)

        b = torch.randn_like(a)
        out = torch.empty_like(a)

        reference = torch.relu(a + b)

        results = {}

        for name, fn in implementations.items():

            fn(a, b, out)
            torch.cuda.synchronize()

            correct = torch.equal(out, reference)

            if not correct:
                error = (out - reference).abs().max().item()
                raise RuntimeError(
                    f"{name} failed correctness: max error={error}"
                )

            latency = benchmark(fn, a, b, out)
            results[name] = latency

        print("\n--- Latency ---")

        for name, latency in results.items():
            print(f"{name:18s}: {latency * 1000:.2f} us")

        fastest = min(results.values())

        print("\n--- Speedup vs fastest ---")

        for name, latency in results.items():
            print(f"{name:18s}: {latency / fastest:.2f}x")

        print("\n--- Speedup vs PyTorch compile ---")

        for name, latency in results.items():
            print(
                f"{name:18s}: "
                f"{results['PyTorch compile'] / latency:.2f}x"
            )

        print("\nCorrectness: all implementations passed")


if __name__ == "__main__":
    main()

# Unified microbenchmark comparing PyTorch eager, torch.compile, Triton, scalar CUDA, and half2 CUDA residual Add+ReLU kernels.
