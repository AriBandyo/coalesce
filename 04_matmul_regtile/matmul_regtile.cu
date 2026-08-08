
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include "regtile.cuh"
#include "../02_matmul_tiled/tiled.cuh"

int main() {
    const int N = 512;
    size_t bytes = (size_t)N * N * sizeof(float);

    float* h_A   = (float*)malloc(bytes);
    float* h_B   = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);

    for (int i = 0; i < N * N; ++i) {
        h_A[i] = (float)((i * 7) % 13) * 0.1f;
        h_B[i] = (float)((i * 3) % 11) * 0.1f;
    }

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    launch_tiled(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_ref, d_C, bytes, cudaMemcpyDeviceToHost);

    cudaMemset(d_C, 0, bytes);
    launch_regtile(d_A, d_B, d_C, N);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("launch failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_C, bytes, cudaMemcpyDeviceToHost);

    double worst = 0.0;
    int    first = -1, bad = 0;
    for (int i = 0; i < N * N; ++i) {
        double d = fabs((double)h_ref[i] - (double)h_out[i]);
        if (d > worst) worst = d;
        if (d > 1e-2) { ++bad; if (first < 0) first = i; }
    }

    printf("max_diff = %.3e   bad elements = %d / %d\n", worst, bad, N * N);
    if (first >= 0) {
        printf("first bad at index %d  (row %d, col %d)\n", first, first / N, first % N);
        printf("  ref = %.4f   got = %.4f\n", h_ref[first], h_out[first]);
    }
    printf("C[0]: ref = %.4f  got = %.4f\n", h_ref[0], h_out[0]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_ref); free(h_out);
    return 0;
}
