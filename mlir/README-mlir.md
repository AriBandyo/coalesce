# Coalesce — MLIR dialect

An out-of-tree MLIR dialect that fuses a matmul with its elementwise consumer
and lowers the result to a call into hand-written CUDA kernels.

This is Phase 3 of the [Coalesce](../README.md) project. Phases 1 and 2 built the
kernels by hand in CUDA, ending at 3,849 GFLOPS on a 4096² register-tiled GEMM on an
RTX 4060 (sm_89), roughly 69% of cuBLAS, with ptxas confirming 62 registers per thread
and zero spills. Phase 3 rebuilds the same optimization as a compiler pass, so every
decision the compiler makes is one that was first made by hand.

## Status

| Phase | Scope                                      | State       |
| ----- | ------------------------------------------ | ----------- |
| 3A    | Dialect scaffolding, `coalesce-opt` driver | Done        |
| 3B    | Fusion rewrite pass, lit tests             | Done        |
| 3C    | Library-call lowering, lit tests           | Done        |
| 3D    | `extern "C"` wrapper, end-to-end benchmark | Not started |

`coalesce_matmul_relu` is declared by the compiler but not yet implemented.
Running the pipeline output through a linker fails until 3D lands.

## Build

Built against the LLVM install vendored by Triton, not a separate LLVM tree:

```
~/.triton/llvm/llvm-850a2b1b-ubuntu-x64-1/
```

That commit hash must match `~/triton/triton/cmake/llvm-hash.txt`. MLIR's API churns
between commits, and a mismatch surfaces as confusing template errors rather than a
clear version complaint.

First-time configure:

```bash
source ~/triton/triton/.venv/bin/activate
cd ~/coalesce/mlir
LLVM_DIR=$(ls -d ~/.triton/llvm/llvm-*-ubuntu-x64*)
cmake -G Ninja -B build \
  -DMLIR_DIR="$LLVM_DIR/lib/cmake/mlir" \
  -DMLIR_INCLUDE_TESTS=ON \
  -DLLVM_EXTERNAL_LIT="$(which lit)" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM_DIR/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_DIR/bin/clang++"
```

Use the `clang` that ships with the vendored LLVM rather than the system `g++`. The
MLIR libraries were built with it, and mixing toolchains across a C++ library boundary
risks ABI mismatches that surface as undefined-symbol walls at link time.

Triton's vendored LLVM does not ship the `count` test utility that `lit` expects. A
replacement lives in `tools-shim/count` and must be copied into `$LLVM_DIR/bin/` before
`check-coalesce` will run.

Thereafter:

```bash
cmake --build build --target coalesce-opt
cmake --build build --target check-coalesce
```

`lit` comes from the Triton venv. `FileCheck` ships with the prebuilt LLVM. Do not mix
this venv with the one at `~/coalesce/01_matmul/.venv`.

The build is `Release` with `NDEBUG`, so `--debug-only=` flags are inert. Reconfigure
with assertions if pattern-level debug output is needed.

## Pipeline

```bash
./build/bin/coalesce-opt input.mlir \
  --coalesce-fuse-epilogue \
  --coalesce-lower-to-library
```

Input:

```mlir
func.func @f(%A: memref<4x4xf32>, %B: memref<4x4xf32>, %D: memref<4x4xf32>) {
  %C = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %D : memref<4x4xf32>, memref<4x4xf32>
  return
}
```

Output:

```mlir
module {
  func.func private @coalesce_matmul_relu(memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>)
  func.func @f(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) {
    call @coalesce_matmul_relu(%arg0, %arg1, %arg2) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> ()
    return
  }
}
```

Two ops become one call, and the intermediate buffer disappears.

## Ops

| Op                               | Operands                  | Notes                                |
| -------------------------------- | ------------------------- | ------------------------------------ |
| `coalesce.matmul`                | lhs, rhs, out             | Writes into a caller-provided buffer |
| `coalesce.relu`                  | input, output             | Elementwise, same convention         |
| `coalesce.fused_matmul_epilogue` | lhs, rhs, out, `epilogue` | Epilogue selected by attribute       |

`EpilogueKind` is an `I32EnumAttr` with `None` and `Relu`.

## Design decisions

### Destination-passing style, not value-producing ops

The ops take a preallocated output buffer and return nothing, mirroring the CUDA kernel
signatures from Phase 2 which take a `float* C` the caller already allocated.

This is the decision that makes the fusion pass non-trivial. Given
`%C = memref.alloc()`, the defining op of `%C` is the **allocation**, not the matmul.
`getDefiningOp<MatmulOp>()` returns the wrong thing. The producer has to be found by
walking `%C`'s users and asking which one declares a write effect on it, which is what
the `Arg<..., [MemWrite]>` annotations in the ODS definitions exist to support. They are
load-bearing, not documentation.

### One fused op with an attribute, not one op per epilogue

`coalesce.fused_matmul_epilogue` carries an `EpilogueKind` rather than there being
separate `fused_matmul_relu`, `fused_matmul_gelu`, `fused_matmul_silu` ops. Adding
SwiGLU for the Qwen3 work later is one `I32EnumAttrCase` plus one `switch` case in the
lowering, not a new op and a new pattern.

### `genSpecializedAttr = 0`

The enum is stored as a plain `IntegerAttr`, so printed IR shows `{epilogue = 1 : i32}`
rather than a symbolic name. The specialized attribute path (`-gen-attrdef-decls` /
`-gen-attrdef-defs`) generated empty files against this LLVM version — `I32EnumAttr` is
not an `AttrDef` record, so the attrdef backend had nothing to emit, and an empty
`GET_ATTRDEF_LIST` expansion left `addAttributes<>()` with an empty template list.

Consequences in the C++:

- Building the op needs `rewriter.getI32IntegerAttr(static_cast<int32_t>(kind))`
- Reading it back needs `op.getEpilogue().getZExtValue()`, since the getter returns an
  `APInt`

Worth revisiting if the symbolic form becomes useful. Not worth blocking on.

### Attributes pull in `BytecodeOpInterface`

An op carrying an attribute stores it in properties, which need bytecode
serialization, so TableGen emits `BytecodeOpInterface::Trait` on the generated class.
`CoalesceOps.h` must therefore include `mlir/Bytecode/BytecodeOpInterface.h` — having
it in `CoalesceDialect.h` is not enough, because the generated op classes land in the
ops header.

### Pass scopes

`coalesce-fuse-epilogue` runs on `func::FuncOp`. The pattern operates within a single
function, and declaring the narrower scope lets the pass manager schedule functions in
parallel.

`coalesce-lower-to-library` runs on `ModuleOp`, because it inserts function
declarations at module scope. A FuncOp pass may not touch IR outside its own function,
so this is a hard requirement rather than a preference.

### The lowering is a plain walk, not a `ConversionPattern`

Types do not change and there is no partial legality to drive. The dialect conversion
framework would add machinery without adding correctness. The walk collects target ops
into a vector before rewriting, since erasing during a `walk` invalidates the iterator.

Memrefs are passed straight through to the call. Unpacking the descriptor into a bare
`float*` is left to `--finalize-memref-to-llvm` later; doing it here would turn the
pass into descriptor plumbing.

## Fusion legality

The rewrite fires only when all four hold:

1. **Exactly one producer.** Two writers to the buffer make it ambiguous which result
   should reach the consumer.
2. **Same block.** Cross-block fusion would move computation across control flow.
3. **Producer precedes consumer.** Otherwise the consumer reads a buffer the producer
   has not written yet.
4. **No other users** (`isExclusivelyConsumedBy`). After fusion the intermediate buffer
   is never written, so any other reader would observe uninitialized memory.

Condition 4 is the interesting one. It is why the ops declare per-operand memory
effects: "does anything else touch this buffer" becomes a question the IR can answer
mechanically instead of a guess.

## Tests

```bash
cmake --build build --target check-coalesce
```

Currently 6 passing, 1 unsupported (Python bindings, disabled in the template).

`test/Coalesce/fuse-epilogue.mlir`

- Fuses a clean producer-consumer chain
- Does **not** fuse when a second consumer reads the buffer
- Does **not** fuse when two matmuls write the buffer

`test/Coalesce/lower-to-library.mlir`

- Lowers a fused op to a call with a matching declaration
- Emits the declaration exactly once when two fused ops share an entry point, which is
  what `lookupSymbol` in `declareEntryPoint` guards against; a duplicate would fail
  module symbol verification

The negative tests are the point. Making a rewrite fire is easy. Knowing when it must
not fire is the part that is actually compiler engineering.

## Layout

```
include/Coalesce/
  CoalesceOps.td          ops, EpilogueKind enum
  CoalescePasses.td       pass declarations
  CMakeLists.txt          tablegen targets (the enum needs explicit
                          mlir_tablegen lines; add_mlir_dialect does not
                          generate enum code)
lib/Coalesce/
  FuseEpilogue.cpp        3B, the fusion pattern
  LowerToLibrary.cpp      3C, the library-call lowering
coalesce-opt/             the driver
test/Coalesce/            lit tests
tools-shim/count          replacement for the lit utility the vendored
                          LLVM does not ship
```

Scaffolding started from `mlir/examples/standalone` in the LLVM monorepo (Apache 2.0
with LLVM exceptions). The template's `coalesce.foo` op and `coalesce-switch-bar-foo`
pass are retained because the template's own lit tests reference them.

The full build log for 3B and 3C, including every error and how it was cleared, is in
[`../docs/phase3.md`](../docs/phase3.md).

## Next

**3D** — write the `extern "C"` wrapper around the Phase 2 kernel, link it, and
benchmark the pipeline output against the unfused path. This is what produces a number
and closes the loop between the compiler and the CUDA work.

**Post-Phase-3** — target Qwen3-1.7B. SwiGLU's `silu(gate_proj(x)) * up_proj(x)` is a
direct instance of the matmul-to-elementwise pattern this dialect already handles.
First step is profiling, not implementation: confirm the SiLU and multiply are a large
enough share of forward-pass runtime to justify fusing before writing the pass.
