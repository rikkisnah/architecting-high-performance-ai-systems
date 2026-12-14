// Chapter 3, GPU Architecture Through a Systems Lens
// Section: Learning the GPU programming model > Running thread blocks on streaming multiprocessors
// Listing: ask the CUDA runtime how many thread blocks fit on one SM and how many waves a launch needs.
// Fragment: these statements belong inside a host function, need the CUDA runtime and stdio
// headers, and refer to the matmul_naive kernel from 01_matmul_naive_launch.cu. It does not
// build or run alone. The output the chapter reports is in outputs/02_occupancy_waves.txt.
// The code below this header is exactly as printed in the chapter.

int M = 4096, N = 8192, threads_per_block = 256;
long long total_blocks = (long long)((N + 15) / 16) * ((M + 15) / 16);

int sms, blocks_per_sm;
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, matmul_naive,
                                              threads_per_block, 0);

long long resident = (long long)sms * blocks_per_sm;         // thread blocks on the GPU at once
long long waves = (total_blocks + resident - 1) / resident;  // rounds needed, rounded up
printf("SMs: %d, thread blocks per SM: %d, resident: %lld\n", sms, blocks_per_sm, resident);
printf("total thread blocks: %lld, waves: %lld\n", total_blocks, waves);
