
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void residual_relu_scalar_kernel(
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

__global__ void residual_relu_half2_kernel(
    const half* a,
    const half* b,
    half* out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    int pairs = n / 2;

    if (i < pairs) {
        const half2* a2 = reinterpret_cast<const half2*>(a);
        const half2* b2 = reinterpret_cast<const half2*>(b);
        half2* out2 = reinterpret_cast<half2*>(out);

        half2 sum = __hadd2(a2[i], b2[i]);
        out2[i] = __hmax2(sum, __float2half2_rn(0.0f));
    }

    if (i == pairs && n % 2 != 0) {
        int j = n - 1;
        half sum = __hadd(a[j], b[j]);
        out[j] = __hmax(sum, __float2half(0.0f));
    }
}

void residual_relu_cuda(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor out,
    bool use_half2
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

    auto stream = at::cuda::getCurrentCUDAStream();

    if (use_half2) {
        int pairs = (n + 1) / 2;
        int pair_blocks = (pairs + threads - 1) / threads;

        residual_relu_half2_kernel<<<
            pair_blocks, threads, 0, stream
        >>>(a_ptr, b_ptr, out_ptr, n);
    } else {
        residual_relu_scalar_kernel<<<
            blocks, threads, 0, stream
        >>>(a_ptr, b_ptr, out_ptr, n);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
