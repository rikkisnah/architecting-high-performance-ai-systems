// Chapter 3, GPU Architecture Through a Systems Lens
// Section: Learning the GPU programming model > Launching kernels, grids, and thread blocks
// Listing: a deliberately simple matrix multiplication kernel and its host-side launch.
// Fragment: the chapter shows only the kernel and the launch function. There is no
// main(), no includes, and no memory allocation, so this file does not build or run alone.
// The code below this header is exactly as printed in the chapter.

// One thread computes one element Y[row][col] = sum over k of X[row][k] * W[k][col].
__global__ void matmul_naive(const float* X, const float* W, float* Y,
                             int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // which row of Y
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // which column of Y
    if (row >= M || col >= N) return;                 // grid may overshoot the edges

    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += X[row * K + k] * W[k * N + col];
    Y[row * N + col] = acc;
}

// Host side: 256 threads per thread block (16 x 16), enough thread blocks to cover Y.
void launch_matmul(const float* X, const float* W, float* Y, int M, int N, int K) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    matmul_naive<<<blocks, threads>>>(X, W, Y, M, N, K);
}
