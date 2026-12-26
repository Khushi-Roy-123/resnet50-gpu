import torch
from torch.utils.cpp_extension import load
from pathlib import Path

root = Path(__file__).resolve().parents[2]

module = load(
    name="residual_relu_cuda_v2",
    sources=[
        str(root / "src/cuda/residual_relu.cpp"),
        str(root / "src/cuda/residual_relu.cu"),
    ],
    extra_cuda_cflags=["-O3"],
    verbose=True,
)

shapes = [
    (16, 256, 56, 56),
    (16, 512, 28, 28),
    (16, 1024, 14, 14),
    (16, 2048, 7, 7),
]

implementations = [
    ("Scalar", module.residual_relu),
    ("Half2", module.residual_relu_half2),
]

def test_case(a, b, name):
    out = torch.empty_like(a)
    expected = torch.relu(a + b)

    for impl_name, fn in implementations:
        fn(a, b, out)
        torch.cuda.synchronize()

        error = (out - expected).abs().max().item()
        correct = torch.equal(out, expected)

        print(f"{name} | {impl_name}: "
              f"max_error={error}, exact={correct}")

        assert correct, f"{name} failed for {impl_name}"

for shape in shapes:
    a = torch.randn(shape, device="cuda", dtype=torch.float16)
    b = torch.randn(shape, device="cuda", dtype=torch.float16)

    a = a.contiguous(memory_format=torch.channels_last)
    b = b.contiguous(memory_format=torch.channels_last)

    print(f"\nShape: {shape}")
    test_case(a, b, str(shape))


a = torch.randn(1001, device="cuda", dtype=torch.float16)
b = torch.randn(1001, device="cuda", dtype=torch.float16)
print("\nOdd-sized test:")
test_case(a, b, "odd-1001")


a_base = torch.randn(1002, device="cuda", dtype=torch.float16)
b_base = torch.randn(1002, device="cuda", dtype=torch.float16)
a = a_base[1:]
b = b_base[1:]

print("\nUnaligned input test:")
test_case(a, b, "unaligned-1001")

print("\nAll correctness tests passed.")

# Correctness tests for scalar and half2 CUDA residual Add+ReLU kernels across ResNet shapes, odd lengths, and unaligned views.
