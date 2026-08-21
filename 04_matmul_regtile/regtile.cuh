#pragma once
#include <cuda_runtime.h>

// 64x64 output tile per block, 8-deep K slice, each thread owns a 4x4 patch.
// Threads = (BM/TM) * (BN/TN) = 16 * 16 = 256.
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 8;
constexpr int TM = 4;
constexpr int TN = 4;


enum  class Epilogue {None , Relu};


template < Epilogue E> 

    __global__ void matmul_regtile(const float* A, const float* B, float* C, int n) {
        __shared__ float As[BM * BK];
        __shared__ float Bs[BK * BN];

        const int tid = threadIdx.x;                  // 0..255

        // COMPUTE mapping: which 4x4 patch of C this thread owns
        const int threadRow = tid / (BN / TN);        // 0..15
        const int threadCol = tid % (BN / TN);        // 0..15

        // LOAD mapping: which elements this thread fetches from global.
        // Deliberately different from the compute mapping — 256 threads cooperate
        // to fill a 64x8 and an 8x64 tile, two elements each.
        const int innerRowA = tid / BK;               // 0..31
        const int innerColA = tid % BK;               // 0..7
        const int strideA   = 256 / BK;               // 32
        const int innerRowB = tid / BN;               // 0..3
        const int innerColB = tid % BN;               // 0..63
        const int strideB   = 256 / BN;               // 4

        // advance to this block's tile origin
        A += blockIdx.y * BM * n;
        B += blockIdx.x * BN;
        C += blockIdx.y * BM * n + blockIdx.x * BN;

        float acc[TM][TN] = {0.0f};
        float regM[TM];
        float regN[TN];

        for (int bk = 0; bk < n; bk += BK) {
            for (int o = 0; o < BM; o += strideA) {
                As[(innerRowA + o) * BK + innerColA] = A[(innerRowA + o) * n + innerColA];
            }
            for (int o = 0; o < BK; o += strideB) {
                Bs[(innerRowB + o) * BN + innerColB] = B[(innerRowB + o) * n + innerColB];
            }
            __syncthreads();

            A += BK;
            B += BK * n;

            // rank-1 outer product update: 8 shared reads -> 16 FMAs
            for (int dot = 0; dot < BK; ++dot) {
                for (int i = 0; i < TM; ++i) {
                    regM[i] = As[(threadRow * TM + i) * BK + dot];
                }
                for (int j = 0; j < TN; ++j) {
                    regN[j] = Bs[dot * BN + threadCol * TN + j];
                }
                for (int i = 0; i < TM; ++i) {
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j] += regM[i] * regN[j];
                    }
                }
            }
            __syncthreads();
        }

        for (int i = 0; i < TM; ++i) {
            for (int j = 0; j < TN; ++j) {
                float v = acc[i][j];
                if constexpr( E == Epilogue::Relu) v = fmaxf(v, 0.0f);
                C[(threadRow * TM +i ) * n  + threadCol * TN + j] = v;

            }
        }
    }



template < Epilogue E >


inline void launch_regtile(const float* A, const float* B, float* C, int n) {
    dim3 block(256);
    dim3 grid(n / BN, n / BM);
    matmul_regtile<E><<<grid, block>>>(A, B, C, n);
}