#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define TILE 16
#define N 1024

__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;

    for (int t = 0; t < n / TILE; ++t) {
        As[threadIdx.y][threadIdx.x] = A[row * n + (t * TILE + threadIdx.x)];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * n + col];
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    C[row * n + col] = acc;
}

int main() {
    size_t bytes = (size_t)N * N * sizeof(float);

    float* h_A = (float*)malloc(bytes);
    float* h_B = (float*)malloc(bytes);
    float* h_C = (float*)malloc(bytes);

    for (int i = 0; i < N * N; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 1.0f;
    }

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid(N / TILE, N / TILE);

    // warm-up
    {
    cudaEvent_t ws, we;
    cudaEventCreate(&ws); cudaEventCreate(&we);
    float warm_ms = 0.0f;
    cudaEventRecord(ws);
    int w = 0;
    do {
        matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, N);
        ++w;
        if ((w % 50) == 0) {
            cudaEventRecord(we);
            cudaEventSynchronize(we);
            cudaEventElapsedTime(&warm_ms, ws, we);
        }
    } while (warm_ms < 1000.0f);
    cudaDeviceSynchronize();
    cudaEventDestroy(ws); cudaEventDestroy(we);
}
    cudaDeviceSynchronize();

    // timed
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int ITERS = 100;
    cudaEventRecord(start);
    for (int i = 0; i < ITERS; ++i) {
        matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_total = 0.0f;
    cudaEventElapsedTime(&ms_total, start, stop);
    float ms = ms_total / ITERS;

    double gflops = (2.0 * N * N * N) / (ms / 1000.0) / 1e9;

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    printf("Tiled: %.3f ms/run, %.1f GFLOPS\n", ms, gflops);
    printf("C[0] = %.1f (expect 1024.0)\n", h_C[0]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    cudaEventDestroy(start); cudaEventDestroy(stop);

    return 0;
}