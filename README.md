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

| Phase | Description                                             | State                                            |
| ----- | ------------------------------------------------------- | ------------------------------------------------ |
| **0** | First measured kernels — vector add, naive matmul       | ✅ Complete                                      |
| **1** | Fused GEMM + bias + GELU — the anchor                   | ✅ Complete                                      |
| 1A    | Tiled matmul, benchmarked                               | ✅ 1031 GFLOPS                                   |
| 1B    | Bottleneck analysis                                     | ✅ Analytical (counters unavailable — see notes) |
| 1C    | Fused kernel + scaling study                            | ✅ 4.01% at N=4096, bit-exact                    |
| 1D    | Writeup                                                 | ✅ [`docs/phase1.md`](docs/phase1.md)            |
| **2** | Second harder kernel + parametrize across shapes/dtypes | ✅ Not started                                   |
| **3** | MLIR dialect + lowering passes                          | ◻ Not started                                    |
| **4** | Autotuning + capstone writeup                           | ◻ Not started                                    |

---

## Results

All measurements on the hardware below, FP32, after boost-clock stabilisation.

### Matmul progression (N=1024, TILE=16)

| Kernel                                  | Time     | Throughput  | vs. previous |
| --------------------------------------- | -------- | ----------- | ------------ |
| `01_matmul` — naive                     | —        | 646 GFLOPS  | baseline     |
| `02_matmul_tiled` — shared-memory tiled | 2.088 ms | 1031 GFLOPS | **1.60×**    |

The tiled kernel runs at **94% of its analytical DRAM-bandwidth ceiling** (1088 GFLOPS
at TILE=16). It is memory-bound, not compute-bound. See `docs/phase1.md` for the
derivation.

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

Standard compile line for every kernel in this repo:

```bash
nvcc -ccbin g++-14 -arch=sm_89 -O3 <source>.cu -o <binary>
```

`-ccbin g++-14` is required — the default host compiler on Ubuntu 25.10 is newer than
CUDA 12.8 supports.

Per directory:

```bash
cd 02_matmul_tiled && nvcc -ccbin g++-14 -arch=sm_89 -O3 matmul_tiled.cu -o matmul_tiled && ./matmul_tiled
cd 03_matmul_fused && nvcc -ccbin g++-14 -arch=sm_89 -O3 matmul_fused.cu -o matmul_fused && ./matmul_fused
```

To inspect register and shared-memory usage (this is how the bottleneck was found —
see `docs/phase1.md`):

```bash
nvcc -ccbin g++-14 -arch=sm_89 -O3 --ptxas-options=-v -c matmul_tiled.cu -o /dev/null
```

---

## Notes for future sessions

- **Benchmarks require a timed warm-up.** GPU Boost causes ~30% run-to-run variance
  otherwise. Every benchmark here runs the kernel continuously until 1000 ms of GPU
  work has elapsed before opening the timed window. Do not remove this.
- **Nsight Compute hardware counters do not work on this machine.** Driver 610.88 uses
  capability-based permissions; WSL2 routes GPU access through `/dev/dxg` and has no
  `/dev/nvidia-caps` to grant. Not fixable from the Linux side, and `sudo` does not
  help. Bottleneck analysis is done analytically instead — the method is documented in
  `docs/phase1.md` and is arguably more instructive.
- **Use `erff`, not the tanh approximation, for GELU.** PyTorch's default is the exact
  erf form. Mixing them produces small mismatches that look like kernel bugs.
- **Choose test data that would expose a broken kernel.** With `A=1, B=1` the
  accumulator lands at 1024, and `GELU(1024) ≈ 1024` — a completely broken activation
  would still look correct. Use `B = 1/N` so the accumulator is 1.0 and the activation
  sees values where the curve actually bends.
