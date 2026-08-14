import torch # import pytorc lib
#import triton python package
import triton  
#imports Triton's kernel programming language as gives it the short name tl
import triton.language as tl 

import argparse


@triton.jit# this is decorator that links this function yo the triton GPU kernel complis it into GPU code
def matmul_kernel(

    a_ptr, b_ptr , c_ptr, # pointers to where the A , B abd C are stored in GPU
    M,N,K,   # are the dimention of the matrix
    # A stride here means How many elements in memory do I have to move to advance by 1 in a particular matrix dimension?
    #Strides:
    #   Tell Triton how to move through a matrix in memory.
    #   A stride is the number of elements to jump when moving by 1
    #   in a particular matrix dimension.
    #
    #   stride_am -> jump needed to move to the next row of A
    #   stride_ak -> jump needed to move to the next column of A
    #
    #   stride_bk -> jump needed to move along the K dimension of B
    #   stride_bn -> jump needed to move along the N dimension of B
    #
    #   stride_cm -> jump needed to move to the next row of C
    #   stride_cn -> jump needed to move to the next column of C
    stride_am,stride_ak,
    stride_bk,stride_bn,
    stride_cm,stride_cn,
    # these are the till size for your Triton Kernel.
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PRECISION: tl.constexpr,
):

#so when performing the matmul, think abot the matrix C ( output ) the entire matrix is divided into tiles right!
# this pid_m and pid_n tells me which row and colum or which tile i am in 
# lets say i have tile(1,2) thenm pid_m =  1, pid_n = 2
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M  + tl.arange(0,BLOCK_M)
    offs_n = pid_n * BLOCK_N  + tl.arange(0,BLOCK_N)
    offs_k = tl.arange(0,BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None , :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None , :] * stride_bn

    acc = tl.zeros((BLOCK_M , BLOCK_N), dtype = tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K

        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remaining),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < k_remaining) & (offs_n[None, :] < N),
            other=0.0,
        )

        acc += tl.dot(a,b, input_precision = PRECISION)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None,:]* stride_cn
    tl.store(
        c_ptrs,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),

    )



def matmul( a, b , BLOCK_M = 64 , BLOCK_N = 64 , BLOCK_K = 16 , num_warps = 4 , num_stages = 3 , precision = "ieee" , return_handle = False):


    assert a.shape[1] == b.shape[0]
    assert a.is_contiguous() and b.is_contiguous()
 
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
 
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
 
    handle = matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        PRECISION=precision,
        num_warps=num_warps, num_stages=num_stages,
    )
 
    if return_handle:
        return c, handle
    return c
 

_L2_FLUSH_BYTES = 256 * 1024 * 1024
_flush_buf = None




def _flush_l2():
    global _flush_buf
    if _flush_buf is None:
        _flush_buf = torch.empty(
            _L2_FLUSH_BYTES // 4, dtype=torch.float32, device="cuda"
        )
    _flush_buf.zero_()





def time_ms(fn, warmup=10, iters=50):
    """Median wall time in ms, L2 flushed before every timed iteration."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
 
    times = []
    for _ in range(iters):
        _flush_l2()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
 
    times.sort()
    return times[len(times) // 2]


 
def gflops(n, ms):
    return (2.0 * n * n * n) / (ms * 1e-3) / 1e9
 



def check_correctness(n=512, precision="ieee"):
    torch.manual_seed(0)
    a = torch.randn((n, n), device="cuda", dtype=torch.float32)
    b = torch.randn((n, n), device="cuda", dtype=torch.float32)
 
    # Reference must be true FP32 regardless of what we're testing,
    # otherwise tf32 gets compared against tf32 and the check is empty.
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = torch.matmul(a, b)
    torch.backends.cuda.matmul.allow_tf32 = prev
 
    out = matmul(a, b, precision=precision)
 
    # tf32 keeps 10 mantissa bits, so the tolerance has to open up.
    max_err = (out - ref).abs().max().item()
    rel = (out - ref).norm() / ref.norm()
    tol = 5e-3 if precision == "tf32" else 1e-5
    ok = rel.item() < tol

    print(f"correctness n={n} precision={precision}: "
          f"{'PASS' if ok else 'FAIL'}  rel_err={rel.item():.3e}  "
          f"max_abs_err={max_err:.3e}")
    return ok



def bench(sizes=(1024, 2048, 4096), precision="ieee"):
    print(f"\nbenchmark  precision={precision}")
    print(f"{'N':>6}  {'triton ms':>10}  {'triton GF':>10}  "
          f"{'torch ms':>10}  {'torch GF':>10}  {'ratio':>7}")
 
    for n in sizes:
        a = torch.randn((n, n), device="cuda", dtype=torch.float32)
        b = torch.randn((n, n), device="cuda", dtype=torch.float32)
 
        t_ms = time_ms(lambda: matmul(a, b, precision=precision))
 
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
        r_ms = time_ms(lambda: torch.matmul(a, b))
        torch.backends.cuda.matmul.allow_tf32 = prev
 
        t_gf, r_gf = gflops(n, t_ms), gflops(n, r_ms)
        print(f"{n:>6}  {t_ms:>10.3f}  {t_gf:>10.1f}  "
              f"{r_ms:>10.3f}  {r_gf:>10.1f}  {t_gf / r_gf:>6.2f}x")
 


SWEEP_CONFIGS = [
    # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages
    (64,  64,  16, 4, 3),   # the shape derived by hand in Phase 2
    (64,  64,  32, 4, 4),
    (128, 64,  32, 4, 3),
    (64,  128, 32, 4, 3),
    (128, 128, 32, 8, 3),
    (128, 128, 64, 8, 4),
]


def sweep(n=4096, precision="ieee"):
    print(f"\nsweep n={n}  precision={precision}")
    print(f"{'BM':>4} {'BN':>4} {'BK':>4} {'warps':>6} {'stages':>7}  "
          f"{'ms':>9}  {'GFLOPS':>9}")
 
    a = torch.randn((n, n), device="cuda", dtype=torch.float32)
    b = torch.randn((n, n), device="cuda", dtype=torch.float32)
 
    results = []
    for bm, bn, bk, w, s in SWEEP_CONFIGS:
        try:
            ms = time_ms(
                lambda: matmul(a, b, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                               num_warps=w, num_stages=s, precision=precision),
                warmup=5, iters=25,
            )
            gf = gflops(n, ms)
            results.append(((bm, bn, bk, w, s), gf))
            print(f"{bm:>4} {bn:>4} {bk:>4} {w:>6} {s:>7}  "
                  f"{ms:>9.3f}  {gf:>9.1f}")
        except Exception as e:
            print(f"{bm:>4} {bn:>4} {bk:>4} {w:>6} {s:>7}  "
                  f"failed: {type(e).__name__}: {e}")
 
    if results:
        best = max(results, key=lambda r: r[1])
        print(f"\nbest: BM={best[0][0]} BN={best[0][1]} BK={best[0][2]} "
              f"warps={best[0][3]} stages={best[0][4]}  ->  {best[1]:.1f} GFLOPS")



def dump_ptx(n=4096, precision="ieee", path="matmul_triton.ptx"):
    a = torch.randn((n, n), device="cuda", dtype=torch.float32)
    b = torch.randn((n, n), device="cuda", dtype=torch.float32)
    _, k = matmul(a, b, precision=precision, return_handle=True)
 
    if k is None or not hasattr(k, "asm"):
        print("\nCould not reach the compiled kernel handle. Fall back to:")
        print("  TRITON_CACHE_DIR=./cache python matmul_triton.py")
        print("  find ./cache -name '*.ptx'")
        return
 
    with open(path, "w") as f:
        f.write(k.asm["ptx"])
    print(f"\nPTX written to {path}")
 
    regs = getattr(k, "n_regs", None)
    spills = getattr(k, "n_spills", None)
    shared = getattr(getattr(k, "metadata", None), "shared", None)
    print(f"registers: {regs}  spills: {spills}  shared: {shared}")
 











    


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=["ieee", "tf32"], default="ieee")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--no-ptx", action="store_true")
    args = p.parse_args()
 
    print(f"triton {triton.__version__}  torch {torch.__version__}  "
          f"{torch.cuda.get_device_name(0)}")
 
    check_correctness(512, precision=args.precision)
    bench(precision=args.precision)
    if args.sweep:
        sweep(precision=args.precision)
    if not args.no_ptx:
        dump_ptx(precision=args.precision)
 