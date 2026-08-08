# Coalesce

**A fusion-driven GPU kernel compiler.**

> Coalesce lowers a high-level fused-operator dialect through MLIR to hand-tuned GPU
> kernels, beating the equivalent eager PyTorch op sequence.

The name carries both meanings deliberately: _coalesced_ memory access (the core GPU
performance term) and _coalescing_ operations together (operator fusion). A library
ships fixed, unfused kernels — it cannot fuse your GEMM + bias + GELU into one kernel
and eliminate the memory round trips. That fusion is the reason this project exists.

This is a **benchmark-driven** project. Every phase deliverable is a _measured_
comparison against a baseline. The numbers are the point: how much faster, and why.

---

## Project structure

The project has two halves, in a locked order. Kernel first, then compiler.

| Half         | Phases | What it is                                                            |
| ------------ | ------ | --------------------------------------------------------------------- |
| **Kernel**   | 0–2    | Hand-write CUDA kernels and make them fast. The tuned-kernel backend. |
| **Compiler** | 3–4    | Make an MLIR frontend _generate_ those kernels automatically.         |

Kernel-first is intentional: it produces something portfolio-visible in weeks, then
deepens into the part most applicants won't have.

---

## Status

| Phase | Description                                         | State                                            |
| ----- | --------------------------------------------------- | ------------------------------------------------ |
| **0** | First measured kernels — vector add, naive matmul   | ✅ Complete                                      |
| **1** | Fused GEMM + bias + GELU — the anchor               | ✅ Complete                                      |
| 1A    | Tiled matmul, benchmarked                           | ✅ (numbers superseded — see Phase 2)            |
| 1B    | Bottleneck analysis                                 | ✅ Analytical (counters unavailable — see notes) |
| 1C    | Fused kernel + scaling study                        | ✅ 4.01% at N=4096, bit-exact                    |
| 1D    | Writeup                                             | ✅ [`docs/phase1.md`](docs/phase1.md)            |
| **2** | Register tiling + corrected harness + shape sweep   | ✅ [`docs/phase2.md`](docs/phase2.md)            |
| 2A    | Benchmark harness rebuild (L2 flush, median timing) | ✅ `bench/bench_utils.cuh`                       |
| 2B    | 4×4 register-tiled kernel                           | ✅ 3849 GFLOPS @ 4096²                           |
| 2C    | cuBLAS baseline + 512–4096 shape sweep              | ✅ `bench/results/phase2.csv`                    |
| **3** | MLIR dialect + lowering passes                      | ◻ Not started                                    |
| **4** | Autotuning + capstone writeup                       | ◻ Not started                                    |

---

## Results

All measurements FP32, square matrices, median-of-100, L2 flushed between timed runs,
after boost-clock stabilisation.

### Kernel progression

| N    | naive | tiled  | regtile | cuBLAS | regtile vs tiled | % of cuBLAS |
| ---- | ----- | ------ | ------- | ------ | ---------------- | ----------- |
| 512  | 759.8 | 989.2  | 2880.7  | 3692.2 | 2.91×            | 78%         |
| 1024 | 781.6 | 1021.5 | 4378.2  | 5115.0 | 4.29×            | 86%         |
| 2048 | 791.1 | 1034.7 | 4504.0  | 5981.2 | 4.35×            | 75%         |
| 4096 | 611.1 | 822.3  | 3848.9  | 5576.4 | 4.68×            | 69%         |

GFLOPS. Reproduce with `cd bench && ./bench_all`; raw output in
`bench/results/phase2.csv`.

**The N=4096 column is the defensible one.** At smaller sizes the operand working set
fits in the 32 MB L2, so those figures are cache-assisted — see `docs/phase2.md` §2.

`max_diff` against the tiled kernel is 0.000e+00 at every size for both naive and
regtile.

### The Phase 1 numbers were corrected

Phase 1 reported the tiled kernel at 1031 GFLOPS against an analytical DRAM ceiling it
should not have been able to exceed. The harness was at fault: no L2 flush between
iterations, so runs 2–100 read operands from a warm cache, and a single event pair
around the whole loop made a mean the only available statistic.

| kernel | Phase 1 (N=1024) | corrected | change |
| ------ | ---------------- | --------- | ------ |
| naive  | 646              | 781.6     | +21%   |
| tiled  | 1031             | 1021.5    | −1%    |

The naive figure moved further than the tiled one, and in the opposite direction — the
old 5-iteration warm-up had been timing a GPU below its boost clock. Full account in
`docs/phase2.md` §1.

### Register tiling

Each thread owns a 4×4 patch of C in registers, turning the inner loop into a rank-1
outer product: 8 shared-memory reads per 16 FMAs instead of 2 reads per 1 FMA — a 4×
gain in arithmetic intensity for identical shared-memory traffic.

```
BM = 64, BN = 64, BK = 8, TM = TN = 4
threads = 256, shared = 4 KB
ptxas: 62 registers, 0 spills → 4 blocks/SM, 67% occupancy
```

Registers, not shared memory, are the binding constraint on this configuration.

### Fusion study (`03_matmul_fused`)

GEMM + bias + GELU, fused into one kernel vs. the same matmul followed by a separate
elementwise kernel.

| N    | Intermediate size | vs. 32 MB L2 | Fused     | Unfused   | Speedup            |
| ---- | ----------------- | ------------ | --------- | --------- | ------------------ |
| 1024 | 4 MB              | fits easily  | 2.0881 ms | 2.1079 ms | **1.009×** (0.95%) |
| 4096 | 64 MB             | 2× over      | 146.13 ms | 151.99 ms | **1.040×** (4.01%) |

Both sizes: `max |fused − unfused| = 0.000e+00` — bit-identical, not merely close.

**The finding:** fusion's value depends on whether the intermediate escapes L2. When
it fits in cache, the round trip you eliminate was already cheap.

> ⚠️ These figures were measured under the **pre-Phase-2 harness** (mean timing, no L2
> flush) and have not been re-run. Both sides of the comparison were measured
> identically, so the _ratio_ is expected to hold; the absolute millisecond figures are
> not comparable to the table above. Re-measurement through `bench_all` is pending.

---

## Repository layout

```
01_matmul/          naive.cuh    + matmul.cu           naive
02_matmul_tiled/    tiled.cuh    + matmul_tiled.cu     shared-memory tiled
03_matmul_fused/    fused.cuh    + matmul_fused.cu     GEMM + bias + GELU
04_matmul_regtile/  regtile.cuh  + matmul_regtile.cu   4×4 register tiled
bench/              bench_utils.cuh, bench_all.cu      harness + driver
docs/               phase1.md, phase2.md
```

Kernels live in `.cuh` headers alongside a host launcher; each `.cu` holds only a
`main()`. This is what lets one driver benchmark every kernel in a single process
against one set of buffers — previously each kernel was its own program with its own
timing code, and cross-kernel comparisons assumed those harnesses were equivalent.

---

## Hardware / environment

|                    |                                      |
| ------------------ | ------------------------------------ |
| GPU                | NVIDIA GeForce RTX 4060 Laptop, 8 GB |
| Architecture       | Ada Lovelace, `sm_89`                |
| FP32 peak          | ~14.6 TFLOPS                         |
| DRAM bandwidth     | ~272 GB/s (128-bit GDDR6 @ 17 Gbps)  |
| L2 cache           | 32 MB                                |
| Registers per SM   | 65,536                               |
| Max threads per SM | 1,536 (48 warps)                     |
| Driver             | 610.88                               |
| CUDA toolkit       | 12.8                                 |
| Host               | WSL2, Ubuntu 25.10                   |
| Host compiler      | g++-14 (via `-ccbin`)                |

---

## Build and run

The full benchmark sweep — every kernel, every shape, one process:

```bash
cd bench
nvcc -arch=sm_89 -ccbin g++-14 -O3 -Xptxas -v bench_all.cu -o bench_all -lcublas
./bench_all
```

Individual kernels, for debugging in isolation:

```bash
cd 02_matmul_tiled   && nvcc -ccbin g++-14 -arch=sm_89 -O3 matmul_tiled.cu   -o matmul_tiled   && ./matmul_tiled
cd 03_matmul_fused   && nvcc -ccbin g++-14 -arch=sm_89 -O3 matmul_fused.cu   -o matmul_fused   && ./matmul_fused
cd 04_matmul_regtile && nvcc -ccbin g++-14 -arch=sm_89 -O3 matmul_regtile.cu -o regtile        && ./regtile
```

`-ccbin g++-14` is required — the default host compiler on Ubuntu 25.10 is newer than
CUDA 12.8 supports. `-lcublas` only for `bench_all`.

`-Xptxas -v` reports register and shared-memory usage per kernel. Worth leaving on: a
register spill in the register-tiled kernel would silently make it slower than the
tiled one.

---

## Notes for future sessions

- **Benchmarks require a timed warm-up.** GPU Boost causes ~30% run-to-run variance
  otherwise. Every benchmark runs the kernel continuously until 1000 ms of GPU work has
  elapsed before opening the timed window. Do not remove this.
- **Benchmarks require an L2 flush between iterations.** A 64 MB buffer (2× L2) is
  `cudaMemsetAsync`'d before each timed run. Without it, a kernel whose working set
  fits in the 32 MB L2 reports above its own DRAM roofline. This is what invalidated
  the Phase 1 numbers.
- **Time each iteration separately, report the median.** One event pair around the
  whole loop makes a mean the only statistic available, and one throttled iteration
  then moves the reported figure.
- **Test data must be able to expose a broken kernel.** `A=1, B=1` hides transposed
  indices — the wrong element holds the same value as the right one. The harness uses
  `((i*7)%13)*0.1f` and `((i*3)%11)*0.1f`, checked against the tiled kernel's output.
  For the fused kernel, `B = 1/N` so the accumulator is 1.0 and GELU sees values where
  the curve actually bends.
- **A kernel-name collision produces wrong numbers, not a build error.** With all
  kernel headers included in one translation unit, a launcher calling `matmul` instead
  of `matmul_tiled` compiles cleanly and silently benchmarks the wrong kernel. Caught
  only because `max_diff` was exactly zero where it had no business being.
- **Nsight Compute hardware counters do not work on this machine.** Driver 610.88 uses
  capability-based permissions; WSL2 routes GPU access through `/dev/dxg` and has no
  `/dev/nvidia-caps` to grant. Not fixable from the Linux side, and `sudo` does not
  help. Bottleneck analysis is done analytically instead — the method is documented in
  `docs/phase1.md` and is arguably more instructive.
- **Use `erff`, not the tanh approximation, for GELU.** PyTorch's default is the exact
  erf form. Mixing them produces small mismatches that look like kernel bugs.
