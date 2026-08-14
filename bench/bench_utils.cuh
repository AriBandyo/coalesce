#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err__));           \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Allocates a buffer 2x the size of L2 and memsets it between timed runs, so
// every iteration starts with A and B evicted. Without this, iterations 2..n
// read operands out of a warm L2 and report above the DRAM roofline.
struct L2Flusher {
    void*  buf   = nullptr;
    size_t bytes = 0;

    L2Flusher() {
        int l2 = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
        bytes = (size_t)l2 * 2;
        CUDA_CHECK(cudaMalloc(&buf, bytes));
        printf("# L2 = %.1f MB, flush buffer = %.1f MB\n",
               l2 / 1048576.0, bytes / 1048576.0);
    }
    ~L2Flusher() { cudaFree(buf); }

    void flush() { CUDA_CHECK(cudaMemsetAsync(buf, 0, bytes)); }
};

// ---------------------------------------------------------------------------
// Runs `launch` until 1000 ms of GPU work has elapsed. The RTX 4060 idles at a
// low clock and ramps to boost only under sustained load; timing before it
// settles produced 650-880 GFLOPS swings on the same kernel in Phase 1.
inline void warmup(const std::function<void()>& launch, float target_ms = 1000.0f) {
    cudaEvent_t ws, we;
    CUDA_CHECK(cudaEventCreate(&ws));
    CUDA_CHECK(cudaEventCreate(&we));

    float elapsed = 0.0f;
    int   n       = 0;
    CUDA_CHECK(cudaEventRecord(ws));
    do {
        launch();
        ++n;
        if ((n % 50) == 0) {
            CUDA_CHECK(cudaEventRecord(we));
            CUDA_CHECK(cudaEventSynchronize(we));
            CUDA_CHECK(cudaEventElapsedTime(&elapsed, ws, we));
        }
    } while (elapsed < target_ms);

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventDestroy(ws);
    cudaEventDestroy(we);
}

// ---------------------------------------------------------------------------
// Times each iteration individually, flushing L2 first, and returns the median.
// Median rather than mean: one throttled or descheduled run shouldn't move the
// reported number, and a per-iteration measurement makes it available at all.
inline float bench_median_ms(const std::function<void()>& launch,
                             L2Flusher& l2, int iters = 100) {
    warmup(launch);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        l2.flush();
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

// ---------------------------------------------------------------------------
inline double gflops(int n, float ms) {
    return (2.0 * n * n * n) / (ms / 1000.0) / 1e9;
}

// Index-dependent test data. All-ones inputs hide transposed-index bugs, because
// the wrong element holds the same value as the right one and the sum still
// comes out to N. Matters for the register-tiled kernel, which has substantially
// more index arithmetic to get wrong.
inline void fill_test_data(float* A, float* B, int n) {
    for (int i = 0; i < n * n; ++i) {
        A[i] = (float)((i * 7) % 13) * 0.1f;
        B[i] = (float)((i * 3) % 11) * 0.1f;
    }
}

inline double max_abs_diff(const float* x, const float* y, size_t count) {
    double worst = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double d = fabs((double)x[i] - (double)y[i]);
        if (d > worst) worst = d;
    }
    return worst;
}