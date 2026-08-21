#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <utility>
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "bench_utils.cuh"
#include "../01_matmul/naive.cuh"
#include "../02_matmul_tiled/tiled.cuh"
#include "../03_matmul_fused/matmul_fused.cuh"
#include "../04_matmul_regtile/regtile.cuh"

int main() {
    const std::vector<int> sizes = {512, 1024, 2048, 4096};

    cublasHandle_t handle;
    cublasCreate(&handle);
    L2Flusher l2;

    FILE* csv = fopen("results/phase2.csv", "w");
    fprintf(csv, "N,kernel,ms,gflops,max_diff\n");
    printf("\n%-6s %-12s %10s %10s %12s\n", "N", "kernel", "ms", "GFLOPS", "max_diff");
    printf("--------------------------------------------------------\n");

    for (int N : sizes) {
        size_t bytes      = (size_t)N * N * sizeof(float);
        size_t bias_bytes = (size_t)N * sizeof(float);

        float* h_A   = (float*)malloc(bytes);
        float* h_B   = (float*)malloc(bytes);
        float* h_ref = (float*)malloc(bytes);
        float* h_out = (float*)malloc(bytes);
        fill_test_data(h_A, h_B, N);

        float *d_A, *d_B, *d_C, *d_bias;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));
        CUDA_CHECK(cudaMalloc(&d_bias, bias_bytes));
        CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_bias, 0, bias_bytes));

        // reference: tiled kernel output, used for correctness on everything else
        launch_tiled(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ref, d_C, bytes, cudaMemcpyDeviceToHost));

        const float alpha = 1.0f, beta = 0.0f;

        std::vector<std::pair<std::string, std::function<void()>>> kernels = {
            {"naive",   [&]{ launch_naive(d_A, d_B, d_C, N); }},
            {"tiled",   [&]{ launch_tiled(d_A, d_B, d_C, N); }},
            // cuBLAS is column-major: passing (B, A) computes row-major A*B
            {"cublas",  [&]{ cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         N, N, N, &alpha,
                                         d_B, N, d_A, N, &beta, d_C, N); }},
            {"regtile", [&]{ launch_regtile<Epilogue::None>(d_A, d_B, d_C, N); }},
        };

        for (auto& [name, launch] : kernels) {
            float  ms = bench_median_ms(launch, l2);
            double gf = gflops(N, ms);

            launch();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out, d_C, bytes, cudaMemcpyDeviceToHost));
            double diff = max_abs_diff(h_ref, h_out, (size_t)N * N);

            printf("%-6d %-12s %10.4f %10.1f %12.2e\n",
                   N, name.c_str(), ms, gf, diff);
            fprintf(csv, "%d,%s,%.6f,%.2f,%.3e\n", N, name.c_str(), ms, gf, diff);
        }
        printf("\n");

        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_bias);
        free(h_A); free(h_B); free(h_ref); free(h_out);
    }

    fclose(csv);
    cublasDestroy(handle);
    return 0;
}
