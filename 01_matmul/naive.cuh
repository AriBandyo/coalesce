#pragma once

#include <cuda_runtime.h>

/* so  we are working with a 2D CUDA thread block so for this project we are using 16 as both
the X and y dimensions. The reason we choose this is because matrix multipliation is a natually 2D.
The reason we are using 256 is beacuse CUDA block size excecutes threads in group of 32 called as warps
i.e 256 threads / 32 gives 8 wraps since we are working for the first time not diving into partial warp
*/
constexpr int NAIVE_BLOCK = 16; // we do this to make sure that tile is available at compile time. 16x16 = 256 blocks

__global__ void matmul ( const float*A , const float*B , float*C , int n ){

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

inline void launch_naive(const float*A , const float*B , float*C , int n ){
    
    /*sets the dimension of one CUDA thread block defines the 2D dimensions of each CUDA thread block
    16 threads in x directions x 16 threads in y direction 
    */
    dim3 block(NAIVE_BLOCK,NAIVE_BLOCK);
    dim3 grid((n+NAIVE_BLOCK-1)/NAIVE_BLOCK,(n+NAIVE_BLOCK-1)/NAIVE_BLOCK);

    matmul <<<grid, block>>> (A,B,C,n);


}