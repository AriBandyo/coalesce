import torch

assert torch.cuda.is_available(), "PyTorch can't see the GPU"

dev = torch.device("cuda")

N = 1024

A = torch.ones(N, N ,device = dev)
B = torch.ones(N , N , device=dev)

for _ in range(5):
    C = torch.matmul(A,B)

torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing = True)
stop = torch.cuda.Event(enable_timing = True)

ITERS = 100

start.record()

for _ in range (ITERS):
    C = torch.matmul(A,B)

stop.record()

torch.cuda.synchronize()


ms = start.elapsed_time(stop) / ITERS

gflops = (2.0* N * N * N) / (ms/1000.0) /1e9
print(f"PyTorch (cuBLAS): {ms:.3f} ms/run, {gflops:.1f} GFLOPS")
print("C[0,0] =", C[0,0].item(), "(expect 1024.0)")