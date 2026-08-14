#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>




int main() {

    const int N = 1024;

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
    

    //call the function formm the header file 
    

    

    // warm-up
    {
    cudaEvent_t ws, we;
    cudaEventCreate(&ws); cudaEventCreate(&we);
    float warm_ms = 0.0f;
    cudaEventRecord(ws);
    int w = 0;
    do {
        launch_tiled(d_A,d_B, d_C , N);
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
        launch_tiled(d_A,d_B, d_C , N);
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