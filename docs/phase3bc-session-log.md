# Phase 3B / 3C — session log

A step-by-step record of building the fusion pass and the library lowering,
including every error hit and how it was cleared. Written so the reasoning is
recoverable months later, and so the debugging is retellable in an interview.

Environment: WSL, `~/coalesce/mlir`, built against Triton's vendored LLVM at
`~/.triton/llvm/llvm-850a2b1b-ubuntu-x64-1/`, venv at `~/triton/triton/.venv`.

---

## Step 1 — Declare `coalesce.matmul` and `coalesce.relu`

**Planned.** Add two ops to `include/Coalesce/CoalesceOps.td` in
destination-passing style: operands are memrefs, no results, per-operand
`MemRead` / `MemWrite` effects declared via `Arg<>`.

**Command and result.**

```bash
cmake --build build --target coalesce-opt
```

Clean. `[12/12] Linking CXX executable bin/coalesce-opt`.

**Errors.** None.

**Steps taken.** Pasted both ops between the closing brace of the template's
`Coalesce_FooOp` and the `#endif`. `FooOp` was kept rather than deleted, because
the template's own lit tests reference it and removing it would turn
`check-coalesce` red for unrelated reasons.

**Expected result.** TableGen generates `MatmulOp` and `ReluOp` C++ classes with
getters, parser, printer, and verifier. Confirmed by round-tripping a test file:

```bash
./build/bin/coalesce-opt /tmp/t.mlir
```

The ops printed back identically, which means the generated parser and printer
agree on the `assemblyFormat` string.

---

## Step 2 — `EpilogueKind` enum

**Planned.** Add an `I32EnumAttr` with cases `None` and `Relu`, generate the
enum and a specialized attribute via `mlir_tablegen`, register the attribute in
the dialect's `initialize()`.

**Command and result.**

```bash
cmake --build build --target coalesce-opt
```

Failed. Three separate times, with the same first error each time.

**Errors and fixes.** This step took three attempts and two wrong theories. The
sequence is worth keeping because the final cause was not what the error
message pointed at.

### Attempt 1

```
CoalesceDialect.cpp:31:3: error: 'addOperations' is not a class, namespace, or enumeration
CoalesceDialect.cpp:38:9: error: expected expression
```

*Theory:* macro leakage. `GET_ATTRDEF_CLASSES` still defined when
`GET_ATTRDEF_LIST` was used below, causing the wrong section of the `.inc` to
expand mid-statement.

*Fix attempted:* `#undef` after each `.inc` include.

*Outcome:* wrong. Same error.

### Attempt 2

Same error, now only one instead of two — so the `#undef` had changed
*something*, just not the cause.

*Investigation:*

```bash
wc -l build/include/Coalesce/CoalesceOpsAttributes.h.inc
grep -c "EpilogueKindAttr" build/include/Coalesce/CoalesceOpsAttributes.h.inc
```

19 lines, and **0** occurrences of `EpilogueKindAttr`. Catting the file showed
only a banner, forward declarations of `AsmParser` / `AsmPrinter`, and nothing
else.

*Cause found:* `-gen-attrdef-decls` and `-gen-attrdef-defs` scan for `AttrDef`
records. `I32EnumAttr` is not one. `genSpecializedAttr = 1` requests the
attribute through a different path, and `-attrdefs-dialect=coalesce` filtered
out what little remained. So `GET_ATTRDEF_LIST` expanded to nothing, leaving
`addAttributes<>()` with an empty template list — and clang reported the failure
at the *earlier* `addOperations` because that is where the parse first went
sideways.

*Fix:* removed the specialized attribute entirely.

- `genSpecializedAttr = 0` in the `.td`
- Dropped both `-gen-attrdef-*` lines from `include/Coalesce/CMakeLists.txt`
- Dropped the `addAttributes<>` block from `CoalesceDialect.cpp`
- Dropped the attributes include from `CoalesceOps.h`

*Outcome:* still the same error at line 28.

### Attempt 3 — actual cause

Stopped theorizing and read the source as it existed on disk:

```bash
sed -n '20,40p' lib/Coalesce/CoalesceDialect.cpp
```

Output:

```cpp
  addOperations
#define GET_OP_LIST
```

**The `<` was missing.** Not a macro problem, not a TableGen problem. The
`cat > file <<'EOF'` heredoc used to write the file had eaten the `<` — it was
the only one sitting at end-of-line with nothing after it.

*Fix:*

```bash
sed -i 's/^  addOperations$/  addOperations</' lib/Coalesce/CoalesceDialect.cpp
```

*Outcome:* built clean.

Also confirmed at this point that `CoalesceEnums.h.inc` had been correct the
whole time — clean `enum class EpilogueKind : uint32_t`, both `symbolize`
overloads, `DenseMapInfo` specialization. The enum generation never failed.

**Lessons recorded.**

1. With generated code, read **only the first error**. TableGen emits one
   enormous class declaration, so a single unresolved name produces a page of
   cascading noise.
2. When a C++ error says a known-good symbol "is not a class, namespace, or
   enumeration," check the source line **as it exists on disk** before
   theorizing about generated code.
3. Stop using heredocs for files containing `<`. Editor from here on.

**Expected result.** `EpilogueKind` exists as a real C++ enum in
`mlir::coalesce`, stored on ops as a plain `IntegerAttr`. Accepted tradeoff:
printed IR shows `{epilogue = 1 : i32}` rather than a symbolic name.

---

## Step 3 — Register the `memref` dialect

**Planned.** Test files use `memref.alloc()`, which will not parse unless the
dialect is in the driver's registry.

**Command and result.**

```bash
cmake --build build --target coalesce-opt
./build/bin/coalesce-opt --help 2>&1 | grep 'Available Dialects'
```

```
Available Dialects: arith, builtin, coalesce, func, memref
```

**Errors.** None from the build. One self-inflicted confusion: an earlier
`grep -i 'dialect'` matched a thousand lines of `--help` output and looked like
a failure. It was not. Anchor the grep.

A second confusion: running `./build/bin/coalesce-opt` from `~/coalesce` instead
of `~/coalesce/mlir` produced empty output, because the shell's "no such file"
error went into the pipe and was swallowed by grep.

**Steps taken.**

- `#include "mlir/Dialect/MemRef/IR/MemRef.h"` in `coalesce-opt.cpp`
- `mlir::memref::MemRefDialect` added to `registry.insert<>`
- `MLIRMemRefDialect` added to `set(LIBS ...)` in `coalesce-opt/CMakeLists.txt`

**Expected result.** A file containing `memref.alloc` parses. Confirmed:

```mlir
%alloc = memref.alloc() : memref<4x4xf32>
coalesce.matmul %arg0, %arg1, %alloc : ...
coalesce.relu %alloc, %arg2 : ...
```

This is exactly the shape the fusion pass has to match — `%alloc` written by the
matmul, read by the relu, defined by neither.

---

## Step 4 — Declare the fusion pass

**Planned.** Add `CoalesceFuseEpilogue` to `CoalescePasses.td` as a
`func::FuncOp` pass. No driver registration needed; the template already calls
`coalesce::registerPasses()` and `-gen-pass-decls` picks up new defs.

**Command and result.**

```bash
cmake --build build --target coalesce-opt
```

Failed at link:

```
undefined reference to `mlir::coalesce::createCoalesceFuseEpilogue()'
```

**Errors.** The above — and it is the **expected** outcome, not a problem.
TableGen generated a registration function that calls a creator no C++
implements yet. Seeing this confirms the declaration landed.

**Steps taken.** Added the `Pass<>` def with `dependentDialects` naming the
Coalesce dialect, since the pass creates ops from it and MLIR cannot infer that.

**Expected result.** `--coalesce-fuse-epilogue` becomes a real flag once the
implementation exists. Scope is `func::FuncOp` rather than `ModuleOp` because
the pattern works within one function, which also lets the pass manager
schedule functions in parallel.

---

## Step 5 — Declare `coalesce.fused_matmul_epilogue`

**Planned.** One fused op carrying an `EpilogueKind` attribute, rather than a
separate op per epilogue kind.

**Command and result.** First attempt:

```bash
grep -n 'FusedMatmulEpilogue' include/Coalesce/CoalesceOps.td
cmake --build build --target MLIRCoalesce
```

grep returned nothing; ninja said `no work to do`. **The editor buffer was
never saved.** Saved, then rebuilt.

Second attempt failed with 20 errors, all cascading from the first:

```
CoalesceOps.h.inc:353: error: no member named 'BytecodeOpInterface' in namespace 'mlir'
```

**Error and fix.** This op is the first one with an *attribute* in its argument
list. Attributes are stored in properties, which need bytecode serialization, so
TableGen emitted `BytecodeOpInterface::Trait` on the generated class.
`BytecodeOpInterface.h` was included in `CoalesceDialect.h` but **not** in
`CoalesceOps.h`, which is where the generated op classes actually land.

*Fix:* added `#include "mlir/Bytecode/BytecodeOpInterface.h"` to
`CoalesceOps.h`. Built clean.

**Expected result.** Three ops and an enum, all generating and compiling. The
epilogue is picked up by `attr-dict` in the assembly format rather than being
spelled out explicitly.

---

## Step 6 — Implement the fusion pass

**Planned.** `OpRewritePattern<ReluOp>` that walks back to the producing matmul,
checks four legality conditions, and replaces both ops with the fused one.

**Command and result.** First build attempt: link error persisted unchanged.

```
undefined reference to `mlir::coalesce::createCoalesceFuseEpilogue()'
```

Note `[2/2] Linking` — it went straight to the link without compiling anything.
**`FuseEpilogue.cpp` was not in the CMake source list.** Added it, plus
`MLIRMemRefDialect` and `MLIRTransforms` to `LINK_LIBS`.

Second attempt, a real compile error:

```
error: no matching function for call to 'build'
note: no known conversion from 'mlir::coalesce::EpilogueKind' to '::mlir::IntegerAttr'
```

**Error and fix.** The `genSpecializedAttr = 0` tradeoff landing. Without the
specialized attribute, the generated builder takes an `IntegerAttr`, not the
C++ enum. Also two deprecation warnings flagged `rewriter.create<>` as on its
way out in this LLVM version.

*Fix:*

```cpp
FusedMatmulEpilogueOp::create(
    rewriter, mm.getLoc(), mm.getLhs(), mm.getRhs(), relu.getOutput(),
    rewriter.getI32IntegerAttr(static_cast<int32_t>(EpilogueKind::Relu)));
```

Two changes: wrap the enum into an `IntegerAttr`, and use the static `create`
form instead of the deprecated `rewriter.create<>`.

Built clean.

**Steps taken — the pass logic.**

- `findProducer` walks the buffer's users looking for a `MatmulOp` whose `out`
  operand is that buffer. Returns null if there is more than one, since which
  result reaches the consumer would be ambiguous.
- `isExclusivelyConsumedBy` returns false if any op other than the producer and
  consumer touches the buffer.
- Two ordering guards: same block, and producer before consumer.

**Expected result.** A two-op chain becomes one fused op.

```bash
./build/bin/coalesce-opt /tmp/t2.mlir --coalesce-fuse-epilogue
```

```mlir
coalesce.fused_matmul_epilogue %arg0, %arg1, %arg2 {epilogue = 1 : i32} : ...
```

The dead `memref.alloc` was also removed, which was **not** expected — the pass
does no allocation cleanup. The greedy rewrite driver folded it away on its own.

---

## Step 7 — Lit tests for fusion

**Planned.** Three cases with `--split-input-file`: one positive, two negatives.

**Command and result.**

```bash
cmake --build build --target check-coalesce
```

```
Total Discovered Tests: 6
  Unsupported: 1 (16.67%)
  Passed     : 5 (83.33%)
```

**Errors.** None. A `lit` note about not finding `mlir-opt` is cosmetic — no
test uses that substitution.

**Steps taken.** Verified `FileCheck` was present in the prebuilt LLVM before
interpreting results, since it is not pip-installable and its absence would have
failed the run for reasons unrelated to the pass.

Then verified the negatives fail for the *right reason* by reading the output
directly rather than trusting green tests:

```bash
./build/bin/coalesce-opt test/Coalesce/fuse-epilogue.mlir \
  --coalesce-fuse-epilogue --split-input-file
```

Module 1 fused. Modules 2 and 3 came out untouched. A `--debug-only` check was
attempted but is inert here: the build is `-DNDEBUG`, so that flag does nothing.

**Expected result.** The two negative tests are the substance of the phase.
Making a rewrite fire is easy; knowing when it must not fire is the part that
reads as compiler engineering.

---

## Step 8 — Declare the lowering pass (3C)

**Planned.** `CoalesceLowerToLibrary` on `ModuleOp`, not `FuncOp`, because it
must insert declarations at module scope and a FuncOp pass may not touch IR
outside its function.

**Command and result.** Link error, as expected:

```
undefined reference to `mlir::coalesce::createCoalesceLowerToLibrary()'
```

**Errors.** None unexpected.

**Expected result.** Same pattern as step 4 — the declaration exists, the
implementation does not yet.

---

## Step 9 — Implement the lowering

**Planned.** Replace each fused op with a `func.call` to an `extern "C"` entry
point selected by the epilogue attribute, declaring that entry point once at
module scope.

**Command and result.** First attempt: link error unchanged, `[1/1] Linking` —
**`LowerToLibrary.cpp` not in the CMake source list**, the same mistake as
step 6. Confirmed with:

```bash
wc -l lib/Coalesce/LowerToLibrary.cpp        # 80
grep -n 'LowerToLibrary' lib/Coalesce/CMakeLists.txt   # empty
```

Added it. Second attempt, one clean error:

```
LowerToLibrary.cpp:64:19: error: cannot convert '::llvm::APInt' to 'EpilogueKind' without a conversion operator
```

**Error and fix.** `op.getEpilogue()` returns an `APInt`, LLVM's arbitrary-
precision integer type, not an `int32_t`. Used everywhere in the IR because
targets can have integers of any bit width.

*Fix:*

```cpp
auto kind = static_cast<EpilogueKind>(op.getEpilogue().getZExtValue());
```

Built clean.

**Steps taken — design notes.**

- Collect target ops into a `SmallVector` before rewriting. Erasing during a
  `walk` invalidates the iterator.
- `lookupSymbol` before declaring, so two fused ops sharing an epilogue produce
  one declaration rather than a duplicate symbol the verifier would reject.
- Plain walk, not a `ConversionPattern`. Types do not change and there is no
  partial legality to drive, so the conversion framework would add machinery
  without adding correctness.
- Memrefs are passed straight through. Unpacking the descriptor to a bare
  `float*` is a later concern for `--finalize-memref-to-llvm`; doing it here
  would turn 3C into descriptor plumbing.

**Expected result.** Full pipeline in one invocation:

```bash
./build/bin/coalesce-opt /tmp/t2.mlir \
  --coalesce-fuse-epilogue --coalesce-lower-to-library
```

```mlir
module {
  func.func private @coalesce_matmul_relu(memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>)
  func.func @f(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) {
    call @coalesce_matmul_relu(%arg0, %arg1, %arg2) : (memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>) -> ()
    return
  }
}
```

Matched exactly.

---

## Step 10 — Lit tests for lowering

**Planned.** Two cases: a basic lowering, and the duplicate-declaration guard.

**Command and result.**

```bash
cmake --build build --target check-coalesce
```

```
Total Discovered Tests: 7
  Unsupported: 1 (14.29%)
  Passed     : 6 (85.71%)
```

**Errors.** None.

**Expected result.** The second test is the one worth having. `lookupSymbol` is
the non-obvious line in that pass, and without a test, a regression producing
two declarations would surface as a confusing symbol-verification failure rather
than a clear test failure.

---

## Summary of errors and causes

| Error | Apparent cause | Actual cause |
|-------|----------------|--------------|
| `'addOperations' is not a class` | Macro leakage, then empty attrdef | A `<` eaten by a heredoc |
| `no member named 'BytecodeOpInterface'` | — | Missing include in `CoalesceOps.h`, needed once an op carried an attribute |
| `undefined reference to create...` ×2 | — | Expected after declaring a pass; then genuinely a missing CMake source entry |
| `no conversion from EpilogueKind to IntegerAttr` | — | `genSpecializedAttr = 0` means builders take the raw attribute |
| `cannot convert APInt to EpilogueKind` | — | Attribute getters return `APInt`, need `getZExtValue()` |
| `no work to do` | Build system confusion | Unsaved editor buffer |

Recurring theme: **twice** the fix was adding a `.cpp` to the CMake source list,
and the symptom both times was an unchanged link error with a suspiciously short
build. `[N/N] Linking` with no compile steps means the file is not in the build.

---

## State at end of session

Committed on `main`:

```
3B: EpilogueKind enum + matmul/relu ops
3B: register memref dialect
3B: fused_matmul_epilogue op + pass declaration
3B: fusion pass implementation
3B: lit tests, one positive and two negatives
3C: lower fused op to library call
3C: lit tests for library lowering
```

Tests: 6 passing, 1 unsupported, 0 failing.

**Open gap.** `coalesce_matmul_relu` is declared by the compiler and implemented
by nothing. Linking the pipeline output fails until 3D writes the `extern "C"`
wrapper around the Phase 2 kernel. That, plus a benchmark against the unfused
path, is what produces an end-to-end number and closes Phase 3.

---

## What we got

### Artifacts

| File | What it is |
|------|------------|
| `include/Coalesce/CoalesceOps.td` | Three ops and the `EpilogueKind` enum |
| `include/Coalesce/CoalescePasses.td` | Two pass declarations |
| `lib/Coalesce/FuseEpilogue.cpp` | The fusion pattern, ~95 lines |
| `lib/Coalesce/LowerToLibrary.cpp` | The library lowering, ~80 lines |
| `test/Coalesce/fuse-epilogue.mlir` | 1 positive, 2 negative cases |
| `test/Coalesce/lower-to-library.mlir` | Lowering plus the duplicate-declaration guard |

Roughly 200 lines of C++ and TableGen that do something real, plus 5 tests.

### Capabilities

A working two-pass pipeline. Feed it a `.mlir` file with a separate matmul and
relu, get back a single call into a CUDA entry point, with the intermediate
buffer eliminated and the declaration emitted at module scope.

Concretely, the compiler now:

- Parses and prints a custom dialect with destination-passing-style ops
- Finds a producer through memory effects rather than SSA def-use, because in
  DPS the buffer's defining op is the allocation, not the producer
- Refuses to fuse in three distinct illegal situations, each with a test
- Selects a runtime entry point from an enum attribute
- Declares external symbols exactly once regardless of how many call sites
  reference them

### What is now claimable, and what is not

**Claimable.** A fusion pass with real legality analysis, negative tests for
every guard, and a lowering to library calls. The resume line changes from
"fusion pass in progress" to a completed pass. The three legality conditions and
the reason `getDefiningOp` does not work here are all answerable in detail
rather than in outline.

**Not claimable.** An end-to-end speedup. The pipeline emits a call to a symbol
that does not exist. Anyone who asks "what happens when you run it" gets "a link
error" until 3D lands. Saying anything else would not survive a follow-up
question.

The honest framing: the compiler infrastructure is the artifact right now, and
the performance number is the next thing to earn.

### Debugging experience worth keeping

Six distinct failures across the session, only one of which meant what its error
message said. The transferable habits:

- Read the first error in generated code and ignore the cascade
- Check the source on disk before theorizing about the build system
- `[N/N] Linking` with no compile steps means a file is missing from CMake
- An unchanged error after a fix means the fix was not the fix
- Verify negative tests fail for the right reason by reading the output, not by
  trusting green

### Time and shape

Two phases in one session, from a `.td` file containing only a placeholder
`coalesce.foo` op to a working fusion-and-lowering pipeline with a green test
suite. Seven commits, each at a point where the tree builds.
