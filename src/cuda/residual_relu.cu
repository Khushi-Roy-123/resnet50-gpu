
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Scalar implementation
__global__ void residual_relu_kernel(
    const half* a,
    const half* b,
    half* out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        half sum = __hadd(a[i], b[i]);
        out[i] = __hmax(sum, __float2half(0.0f));
    }
}

// Half2 implementation: two FP16 elements per thread
__global__ void residual_relu_half2_kernel(
    const half2* a,
    const half2* b,
    half2* out,
    int pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < pairs) {
        half2 sum = __hadd2(a[i], b[i]);
        out[i] = __hmax2(sum, __float2half2_rn(0.0f));
    }
}

// Handles one remaining element when n is odd
__global__ void residual_relu_tail_kernel(
    const half* a,
    const half* b,
    half* out,
    int i
) {
    half sum = __hadd(a[i], b[i]);
    out[i] = __hmax(sum, __float2half(0.0f));
}

void residual_relu_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
) {
    int n = a.numel();

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    const half* a_ptr =
        reinterpret_cast<const half*>(a.data_ptr<at::Half>());

    const half* b_ptr =
        reinterpret_cast<const half*>(b.data_ptr<at::Half>());

    half* out_ptr =
        reinterpret_cast<half*>(out.data_ptr<at::Half>());

    residual_relu_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(a_ptr, b_ptr, out_ptr, n);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void residual_relu_half2_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out
) {
    int n = a.numel();
    int pairs = n / 2;

    const half* a_ptr =
        reinterpret_cast<const half*>(a.data_ptr<at::Half>());

    const half* b_ptr =
        reinterpret_cast<const half*>(b.data_ptr<at::Half>());

    half* out_ptr =
        reinterpret_cast<half*>(out.data_ptr<at::Half>());

    auto stream = at::cuda::getCurrentCUDAStream();

    if (pairs > 0) {
        int threads = 256;
        int blocks = (pairs + threads - 1) / threads;

        residual_relu_half2_kernel<<<
            blocks, threads, 0, stream
        >>>(
            reinterpret_cast<const half2*>(a_ptr),
            reinterpret_cast<const half2*>(b_ptr),
            reinterpret_cast<half2*>(out_ptr),
            pairs
        );

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (n % 2 != 0) {
        residual_relu_tail_kernel<<<1, 1, 0, stream>>>(
            a_ptr, b_ptr, out_ptr, n - 1
        );

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
