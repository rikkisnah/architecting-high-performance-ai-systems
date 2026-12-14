// Chapter 3, GPU Architecture Through a Systems Lens
// Section: Tracing a matrix multiplication from HBM to Tensor Cores and back > Step 8: Writing the tile in the epilogue
// Listing: bias add, GELU, and residual add as three separate kernels, then fused into one.
// Fragment: kernels only. There is no host program, timing code, or launch, so this file does
// not build or run alone. The timings the chapter reports are in outputs/04_kernel_fusion_epilogue.txt.
// The code below this header is exactly as printed in the chapter.

// GELU, tanh approximation.
__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
// Unfused: three kernels, each reads and writes the whole tensor in global memory.
__global__ void add_bias(float* t, const float* bias, int cols, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[i] += bias[i % cols];
}
__global__ void apply_gelu(float* t, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[i] = gelu(t[i]);
}
__global__ void add_residual(float* t, const float* residual, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[i] += residual[i];
}
// Fused: one pass. The intermediate values never leave registers.
__global__ void bias_gelu_residual(const float* acc, const float* bias,
                                   const float* residual, float* y, int cols, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu(acc[i] + bias[i % cols]) + residual[i];
}
