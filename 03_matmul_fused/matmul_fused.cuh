#pragma once
#include <cuda_runtime.h>
#include "../02_matmul_tiled/tiled.cuh"

constexpr float INV_SQRT2 = 0.70710678118654752440f;

__global__ void bias_gelu(float* C, const float* bias, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int col = idx % n;
    float v = C[idx] + bias[col];
    C[idx] = 0.5f * v * (1.0f + erff(v * INV_SQRT2));
}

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

    acc += bias[col];
    acc = 0.5f * acc * (1.0f + erff(acc * INV_SQRT2));
    C[row * n + col] = acc;
}

inline void launch_fused(const float* A, const float* B, const float* bias,
                         float* C, int n) {
    dim3 block(TILE, TILE);
    dim3 grid(n / TILE, n / TILE);
    matmul_fused<<<grid, block>>>(A, B, bias, C, n);
}

inline void launch_unfused(const float* A, const float* B, const float* bias,
                           float* C, int n) {
    launch_tiled(A, B, C, n);
    int threads = 256;
    int blocks  = (n * n + threads - 1) / threads;
    bias_gelu<<<blocks, threads>>>(C, bias, n);
}