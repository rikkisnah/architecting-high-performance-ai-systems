// Chapter 3, GPU Architecture Through a Systems Lens
// Section: Learning the GPU programming model > Scheduling warps
// Listing: a kernel that stages one value per thread in shared memory, then computes with it.
// Fragment: kernel only, with the launch shown as a comment. There is no host program, so this
// file does not build or run alone.
// The code below this header is exactly as printed in the chapter.

// Stage one value per thread in shared memory, then do a few multiply-adds.
// Nothing here mentions warps. While one warp waits for its global load,
// the SM scheduler issues instructions from another resident warp.
__global__ void scale_shift_tile(const float* in, float* out, int n) {
    extern __shared__ float tile[];                  // one float per thread
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tile[threadIdx.x] = in[i];            // slow global load
    __syncthreads();                                 // the whole thread block has loaded
    if (i < n) {
        float v = tile[threadIdx.x];
        for (int r = 0; r < 4; ++r) v = v * 1.5f + 0.25f;  // a few multiply-adds
        out[i] = v;
    }
}
// Launch: scale_shift_tile<<<(n + 255) / 256, 256, 256 * sizeof(float)>>>(in, out, n);
