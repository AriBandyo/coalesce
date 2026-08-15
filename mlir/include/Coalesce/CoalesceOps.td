//===- CoalesceOps.td - Coalesce dialect ops -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_OPS
#define COALESCE_OPS

include "Coalesce/CoalesceTypes.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def EpilogueKind : I32EnumAttr<"EpilogueKind",
    "Elementwise operation fused into a matmul epilogue",
    [
      I32EnumAttrCase<"None", 0, "none">,
      I32EnumAttrCase<"Relu", 1, "relu">,
    ]> {
  let cppNamespace = "::mlir::coalesce";
  let genSpecializedAttr = 0;
}

def Coalesce_FooOp : Coalesce_Op<"foo", [Pure,
                                             SameOperandsAndResultType]> {
    let summary = "Illustrates how to define an operation.";
    let description = [{
        The `coalesce.foo` operation illustrates how to define a new
        operation in a dialect. It uses an operation trait to declare that it
        has no side effects.

        This operation takes an integer argument and returns an integer.

        Example:

```mlir
        %0 = arith.constant 2 : i32
        // Apply the foo operation to %0
        %1 = coalesce.foo %0 : i32
```
    }];

    let arguments = (ins I32:$input);
    let results = (outs I32:$res);

    let assemblyFormat = [{
        $input attr-dict `:` type($input)
    }];
}

def Coalesce_MatmulOp : Coalesce_Op<"matmul"> {
    let summary = "Matrix multiply writing into a preallocated buffer";
    let description = [{
        Computes `out = lhs * rhs` into a caller-provided destination buffer.
        Mirrors the CUDA kernel signature from Phase 2, which takes a
        preallocated `C` rather than returning one.
    }];

    let arguments = (ins Arg<AnyMemRef, "lhs", [MemRead]>:$lhs,
                         Arg<AnyMemRef, "rhs", [MemRead]>:$rhs,
                         Arg<AnyMemRef, "out", [MemWrite]>:$out);

    let assemblyFormat = [{
        $lhs `,` $rhs `,` $out attr-dict
        `:` type($lhs) `,` type($rhs) `,` type($out)
    }];
}

def Coalesce_ReluOp : Coalesce_Op<"relu"> {
    let summary = "Elementwise ReLU writing into a preallocated buffer";
    let description = [{
        Computes `output = max(input, 0)` elementwise into a caller-provided
        destination buffer.
    }];

    let arguments = (ins Arg<AnyMemRef, "input", [MemRead]>:$input,
                         Arg<AnyMemRef, "output", [MemWrite]>:$output);

    let assemblyFormat = [{
        $input `,` $output attr-dict `:` type($input) `,` type($output)
    }];
}
def Coalesce_FusedMatmulEpilogueOp : Coalesce_Op<"fused_matmul_epilogue"> {
    let summary = "Matmul with a fused elementwise epilogue";
    let description = [{
        Computes `out = epilogue(lhs * rhs)` in a single operation, avoiding
        the intermediate buffer a separate matmul and elementwise op would
        require. The `epilogue` attribute selects which elementwise function
        is applied.
    }];

    let arguments = (ins Arg<AnyMemRef, "lhs", [MemRead]>:$lhs,
                         Arg<AnyMemRef, "rhs", [MemRead]>:$rhs,
                         Arg<AnyMemRef, "out", [MemWrite]>:$out,
                         EpilogueKind:$epilogue);

    let assemblyFormat = [{
        $lhs `,` $rhs `,` $out attr-dict
        `:` type($lhs) `,` type($rhs) `,` type($out)
    }];
}

#endif // COALESCE_OPS