#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define TILE 16
#define N 4096
#define INV_SQRT2 0.70710678118654752440f

// ---------- kernel 1: plain tiled matmul (unfused baseline) ----------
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

// ---------- kernel 2: separate elementwise bias + GELU ----------
__global__ void bias_gelu(float* C, const float* bias, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int col = idx % n;
    float v = C[idx] + bias[col];
    C[idx] = 0.5f * v * (1.0f + erff(v * INV_SQRT2));
}

// ---------- kernel 3: FUSED matmul + bias + GELU ----------
__global__ void matmul_fused(const float* A, const float* B, const float* bias,
                             float* C, int n) {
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

    // ---- THE FUSION: epilogue applied while acc is still in a register ----
    acc += bias[col];
    acc = 0.5f * acc * (1.0f + erff(acc * INV_SQRT2));
    C[row * n + col] = acc;
}

int main() {
    size_t bytes      = (size_t)N * N * sizeof(float);
    size_t bias_bytes = (size_t)N * sizeof(float);

    float* h_A    = (float*)malloc(bytes);
    float* h_B    = (float*)malloc(bytes);
    float* h_bias = (float*)malloc(bias_bytes);
    float* h_Cf   = (float*)malloc(bytes);
    float* h_Cu   = (float*)malloc(bytes);

    for (int i = 0; i < N * N; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 1.0f / (float)N;
    }
    for (int i = 0; i < N; ++i) {
        h_bias[i] = (float)(i % 5) - 2.0f;
    }

    float *d_A, *d_B, *d_bias, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_bias, bias_bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias, bias_bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid(N / TILE, N / TILE);

    int ew_threads = 256;
    int ew_blocks  = (N * N + ew_threads - 1) / ew_threads;

    // warm-up until boost clock settles
    {
        cudaEvent_t ws, we;
        cudaEventCreate(&ws); cudaEventCreate(&we);
        float warm_ms = 0.0f;
        cudaEventRecord(ws);
        int w = 0;
        do {
            matmul_fused<<<grid, block>>>(d_A, d_B, d_bias, d_C, N);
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

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int ITERS = 100;
    float ms_total = 0.0f;

    // timed: FUSED
    cudaEventRecord(start);
    for (int i = 0; i < ITERS; ++i) {
        matmul_fused<<<grid, block>>>(d_A, d_B, d_bias, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_total, start, stop);
    float ms_fused = ms_total / ITERS;
    cudaMemcpy(h_Cf, d_C, bytes, cudaMemcpyDeviceToHost);

    // timed: UNFUSED
    cudaEventRecord(start);
    for (int i = 0; i < ITERS; ++i) {
        matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, N);
        bias_gelu<<<ew_blocks, ew_threads>>>(d_C, d_bias, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_total, start, stop);
    float ms_unfused = ms_total / ITERS;
    cudaMemcpy(h_Cu, d_C, bytes, cudaMemcpyDeviceToHost);

    // correctness
    double max_diff = 0.0;
    for (int i = 0; i < N * N; ++i) {
        double d = fabs((double)h_Cf[i] - (double)h_Cu[i]);
        if (d > max_diff) max_diff = d;
    }

    double gflops_fused   = (2.0 * N * N * N) / (ms_fused   / 1000.0) / 1e9;
    double gflops_unfused = (2.0 * N * N * N) / (ms_unfused / 1000.0) / 1e9;

    printf("Fused:   %.4f ms/run, %.1f GFLOPS\n", ms_fused,   gflops_fused);
    printf("Unfused: %.4f ms/run, %.1f GFLOPS\n", ms_unfused, gflops_unfused);
    printf("Speedup: %.3fx  (%.2f%% faster)\n",
           ms_unfused / ms_fused, (ms_unfused / ms_fused - 1.0) * 100.0);
    printf("Max |fused - unfused| = %.3e  (expect ~0)\n", max_diff);
    printf("C[0] = %.6f  (expect -0.158655, GELU(-1))\n", h_Cf[0]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_bias); cudaFree(d_C);
    free(h_A); free(h_B); free(h_bias); free(h_Cf); free(h_Cu);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}