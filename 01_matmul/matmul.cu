#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define N  1024 // square N X N matrices 
#define TITLE 16 // 16x16 = 256 threads per block

// the GPU read this part

__global__ void matmul (const float* A, const float* B , float * C , int n) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    //cmputation of dot product
    if (row < n && col < n){
        float sum = 0.0f;
        for (int k = 0 ; k< n ; ++k){
            sum += A[row*n+k] * B[k*n +col];
        }
        C[row * n +col] = sum;
    }

}

int main() {
    size_t bytes = (size_t) N * N *sizeof(float);
    // this is h tag that means that h tags which is for the CPU side array
    float *h_A = (float*)malloc(bytes) ;
    float *h_B = (float*)malloc(bytes) ; 
    float *h_C = (float*)malloc(bytes);

    for ( int i = 0 ; i < N *N; ++i){
        h_A[i] = 1.0f;
        h_B [i] = 1.0f;

    }

    // this has a tag d which means that this is for the GPU side array
    float *d_A , *d_B , *d_C;
    cudaMalloc(&d_A, bytes); 
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // copy data into the GPU

    cudaMemcpy(d_A , h_A , bytes , cudaMemcpyHostToDevice);
    cudaMemcpy(d_B , h_B , bytes , cudaMemcpyHostToDevice);

    dim3 block(TITLE,TITLE);
    dim3 grid((N + TITLE - 1) / TITLE , (N + TITLE - 1)/ TITLE);

    matmul<<<grid,block>>>(d_A, d_B , d_C , N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
    printf("C[0] = %.1f  (expect %d.0)\n", h_C[0], N);

    // ---- timing: warm up, then average over many runs ----
    const int WARMUP = 5, ITERS = 100;
    for (int i = 0; i < WARMUP; ++i) matmul<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < ITERS; ++i) matmul<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    float per = ms / ITERS;
    double gflops = (2.0 * N * N * N) / (per / 1000.0) / 1e9;
    printf("naive matmul: %.3f ms/run, %.1f GFLOPS\n", per, gflops);

    // 4. cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;







}