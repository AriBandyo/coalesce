# Phase 2 — Register Tiling and a Corrected Benchmark Harness

Hardware: RTX 4060 Laptop (AD107, sm_89), 32 MB L2, WSL2 / Ubuntu, CUDA 12.8.
All figures are median-of-100, fp32, square matrices, L2 flushed between runs.

---

## Summary

| N | naive | tiled | regtile | cuBLAS | regtile vs tiled | regtile as % of cuBLAS |
|------|-------|--------|---------|--------|------------------|------------------------|
| 512  | 759.8 | 989.2  | 2880.7  | 3692.2 | 2.91× | 78% |
| 1024 | 781.6 | 1021.5 | 4378.2  | 5115.0 | 4.29× | 86% |
| 2048 | 791.1 | 1034.7 | 4504.0  | 5981.2 | 4.35× | 75% |
| 4096 | 611.1 | 822.3  | 3848.9  | 5576.4 | 4.68× | 69% |

GFLOPS. Raw timings in `bench/results/phase2.csv`.

---

## 1. The harness was wrong, and the Phase 1 numbers were not comparable

Phase 1 reported 1031 GFLOPS for the tiled kernel against an analytical DRAM
roofline of 924 GFLOPS. A kernel cannot exceed its own roofline. Rather than
publish the flattering number, the harness was rebuilt.

Two defects:

**No cache flush between iterations.** The timing loop ran the kernel 100 times
back to back. At N=1024, A and B total 8 MB against a 32 MB L2, so iteration 1
read from DRAM and iterations 2–100 read from cache. The reported figure
described a cache-resident kernel while the roofline assumed DRAM traffic.

**Mean instead of median, and no way to compute anything else.** A single
`cudaEventRecord` pair wrapped the entire loop, producing one aggregate divided
by the iteration count. Individual runs were never measured, so a median was not
available and a single throttled iteration moved the reported number.

A third issue, found in Phase 1, was also folded in: warm-up ran 5 iterations
(~15 ms), far short of what the GPU needs to reach its boost clock. This caused
650–880 GFLOPS swings on identical code.

### The corrected harness

`bench/bench_utils.cuh`:

- **L2 flush.** A buffer of twice the queried L2 size (64 MB here) is
  `cudaMemsetAsync`'d before each timed iteration. Same stream as the kernel, so
  ordering is guaranteed and the memset falls outside the event window.
- **Per-iteration timing.** Event pair inside the loop; 100 samples collected,
  sorted, median taken.
- **Warm-up to 1000 ms** of real kernel work before measurement begins.
- **Index-dependent test data.** Phase 1 filled A and B with 1.0f, which hides
  transposed-index bugs — the wrong element holds the same value as the right one
  and the sum still comes out to N. Inputs are now `((i*7)%13)*0.1f` and
  `((i*3)%11)*0.1f`, and correctness is a comparison against the tiled kernel's
  output rather than a known constant.

### Effect

| kernel | Phase 1 (N=1024) | corrected | change |
|--------|------------------|-----------|--------|
| naive  | 646  | 781.6  | +21% |
| tiled  | 1031 | 1021.5 | −1%  |

The tiled figure barely moved. The naive figure rose 21%, because the
insufficient warm-up had been timing a GPU that had not reached boost clock —
the larger error was in the direction of *understating* performance.

---

## 2. The roofline holds only once the working set exceeds L2

The corrected tiled kernel still reports above the 924 GFLOPS analytical ceiling
at N ≤ 2048, peaking at 1034.7. This is not a measurement artifact.

The roofline assumes every operand read reaches DRAM. Flushing L2 guarantees a
cold *start*; it cannot stop a kernel from caching its own working set as it
runs. At N=2048 the two input matrices total 32 MB against a 32 MB L2, so most
operand re-reads are served by cache and the DRAM-traffic assumption does not
hold.

At N=4096 the working set is 192 MB, L2 cannot hold it, and tiled drops to 822.3
— below the roofline, where the model predicts.

**The analytical roofline is therefore only valid at N=4096 on this hardware.**
The N=4096 figures are the defensible ones; smaller sizes are L2-assisted and
should be quoted as such.

---

## 3. Register tiling

Shared-memory tiling fixes *where* operands come from. It does not change
arithmetic intensity: one thread computes one output element, one FMA per two
shared-memory reads. The kernel remains bound on shared-memory bandwidth, and no
choice of TILE moves it.

Register tiling changes the ratio. Each thread owns a 4×4 patch of C held in
registers. Per k-step it loads 4 values of A and 4 of B — 8 shared reads — and
performs 16 FMAs as a rank-1 outer product update.

**2 reads per FMA → 8 reads per 16 FMAs. A 4× improvement in arithmetic
intensity for identical shared-memory traffic.**

### Configuration

```
BM = 64, BN = 64   // output tile per block
BK = 8             // K-slice depth
TM = 4,  TN = 4    // per-thread patch
threads = (BM/TM) * (BN/TN) = 256
shared  = (64*8 + 8*64) * 4 = 4 KB
```

### Two index mappings

The structural difference from the tiled kernel, and where the bugs live. Each
thread has two unrelated identities:

- **Load mapping** — 256 threads cooperatively fill a 64×8 tile of A and an 8×64
  tile of B, two elements each, via strided loops (`strideA = 32`, `strideB = 4`).
- **Compute mapping** — the same 256 threads, re-indexed as a 16×16 grid, each
  owning a 4×4 output patch.

In the tiled kernel these are the same mapping, which is why it is simpler.

### Staging into registers is load-bearing

```cuda
for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow*TM + i)*BK + dot];
for (int j = 0; j < TN; ++j) regN[j] = Bs[dot*BN + threadCol*TN + j];
for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j)
        acc[i][j] += regM[i] * regN[j];
```

Without hoisting the 8 reads out of the 16-iteration inner loop, the compiler
re-reads shared memory per FMA and the intensity gain does not materialize.

### Occupancy

`ptxas -v`: **62 registers, 0 bytes spill stores, 0 bytes spill loads, 4096 bytes
shared.** Shared memory matches the tile geometry exactly: (64×8 + 8×64) × 4 =
4096 B.

At 62 registers × 256 threads = 15,872 registers per block, an SM's 65,536-entry
register file admits **4 blocks — 1024 of 1536 resident threads, 67% occupancy.**
The kernel sits one register from a cliff: at 65 registers only 3 blocks fit and
occupancy falls to 50%. **Registers, not shared memory, are the binding
constraint** — 4 KB × 4 blocks is 16 KB against ~100 KB available.

Spilling `acc` to local memory is the failure mode that produces a working but
pointless kernel; 16 accumulators per thread is the parameter most likely to push
past the register budget.

---

## 4. Results

Register tiling delivers **4.68× over tiled at N=4096**, reaching 69% of cuBLAS.

The gain exceeds the ~2× that arithmetic intensity alone predicts. A second
factor contributes: barrier frequency. The tiled kernel synchronizes every 16
k-steps with one FMA of work per thread between barriers; regtile synchronizes
every 8 k-steps with 128 FMAs per thread between barriers. Synchronization
overhead per unit of work drops by more than an order of magnitude.

### Rolloff differs by kernel

Tiled peaks at N=2048 (1034.7). Regtile peaks at N=1024 (4378.2) and declines
through 2048 and 4096. The register-tiled kernel holds 4× the working set per
block across registers and shared memory, shifting both occupancy and the point
at which L2 stops absorbing operand traffic. The two kernels are limited by
different resources and do not degrade together.

### Correctness

`max_diff` against the tiled kernel is **0.000e+00** at every size, with 0 of
262,144 elements exceeding a 1e-2 threshold at N=512 (`C[0]`: ref 151.9100, got
151.9100).

Naive and tiled are bit-identical by construction — both accumulate k linearly,
and tiling changes only where operands are fetched from. Regtile accumulates as
4×4 outer products in a genuinely different order, so exact agreement is a
stronger result. It holds because the test inputs are small multiples of 0.1 over
K ≤ 4096, keeping partial sums in a range where fp32 addition is exact. Random
inputs would be expected to diverge at ~1e-3.

---

## 5. What this does not address

- **Tensor Cores.** cuBLAS reaches ~5.5 TFLOPS partly via TF32 on the fp32 path.
  A pure CUDA-core kernel has a lower ceiling; closing the remaining 31% would
  require `wmma`/`mma` intrinsics.
- **8×8 thread tiles.** TM=TN=8 means 64 accumulators per thread rather than 16.
  At 62 registers for the 4×4 configuration this will spill unless BM/BN and the
  thread count are rebalanced — the standard resolution is BM=BN=128 with 256
  threads, keeping the per-thread patch at 8×8 while quadrupling the block's
  output tile.
- **Vectorized loads.** Global loads are scalar. `float4` would cut instruction
  count on the load path.
- **Bank conflicts.** `As` is stored row-major, so the `regM` load reads 4 floats
  at stride BK=8. Storing `As` transposed would make those reads contiguous.
- **Double buffering.** Loads and compute are serialized by `__syncthreads()`.
  Prefetching the next K-slice during compute would hide load latency.
- **Non-square and non-divisible shapes.** All kernels assume N divisible by the
  tile dimensions. No bounds guards.
- **Hardware counters.** Nsight Compute counters are blocked under WSL2 on this
  driver, so the roofline is analytical, derived from `ptxas` output and published
  bandwidth figures rather than measured DRAM traffic.

---

## Reproducing

```bash
cd bench
nvcc -arch=sm_89 -ccbin g++-14 -O3 -Xptxas -v bench_all.cu -o bench_all -lcublas
./bench_all
```

Writes `bench/results/phase2.csv`.
