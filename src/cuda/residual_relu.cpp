#include <torch/extension.h>
#include <cstdint>

void residual_relu_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
);

void residual_relu_half2_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
);

void check_inputs(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& out
) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && out.is_cuda(),
                "All tensors must be CUDA");

    TORCH_CHECK(a.sizes() == b.sizes() && a.sizes() == out.sizes(),
                "Shape mismatch");

    TORCH_CHECK(a.scalar_type() == torch::kFloat16 &&
                b.scalar_type() == torch::kFloat16 &&
                out.scalar_type() == torch::kFloat16,
                "All tensors must be FP16");

    TORCH_CHECK(a.device() == b.device() &&
                a.device() == out.device(),
                "Device mismatch");

    TORCH_CHECK(a.numel() > 0, "Tensors cannot be empty");

    TORCH_CHECK(
        (a.is_contiguous() || a.is_contiguous(at::MemoryFormat::ChannelsLast)) &&
        (b.is_contiguous() || b.is_contiguous(at::MemoryFormat::ChannelsLast)) &&
        (out.is_contiguous() || out.is_contiguous(at::MemoryFormat::ChannelsLast)),
        "Tensors must be contiguous or channels-last"
    );
}

void residual_relu(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
) {
    check_inputs(a, b, out);
    residual_relu_cuda(a, b, out);
}

void residual_relu_half2(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
) {
    check_inputs(a, b, out);


    bool aligned =
        reinterpret_cast<uintptr_t>(a.data_ptr()) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(b.data_ptr()) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 4 == 0;

    if (!aligned) {
        residual_relu_cuda(a, b, out);
        return;
    }

    residual_relu_half2_cuda(a, b, out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("residual_relu", &residual_relu, "Scalar residual ReLU");
    m.def("residual_relu_half2", &residual_relu_half2, "Half2 residual ReLU");
}

/* PyBind11 C++ binding validating inputs and dispatching scalar or 4-byte-aligned half2 CUDA residual Add+ReLU kernels. */
