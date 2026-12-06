#include <cuda_runtime.h>

__global__ void sum_kernel(const float* input, float* result, int N) {
    if (blockIdx.x ==0 && threadIdx.x ==0) {
        for (int i=0; i<N; i++) {
            *result += input [i];
        }
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
