//===- CoalescePasses.td - Coalesce dialect passes -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_PASS
#define COALESCE_PASS

include "mlir/Pass/PassBase.td"

def CoalesceSwitchBarFoo: Pass<"coalesce-switch-bar-foo", "::mlir::ModuleOp"> {
  let summary = "Switches the name of a FuncOp named `bar` to `foo` and folds.";
  let description = [{
    Switches the name of a FuncOp named `bar` to `foo` and folds.
    ```
    func.func @bar() {
      return
    }
    // Gets transformed to:
    func.func @foo() {
      return
    }
    ```
  }];
}
def CoalesceFuseEpilogue : Pass<"coalesce-fuse-epilogue", "::mlir::func::FuncOp"> {
  let summary = "Fuse a matmul with its sole elementwise consumer";
  let description = [{
    Rewrites a `coalesce.matmul` feeding a `coalesce.relu` into a single
    `coalesce.fused_matmul_epilogue`. Only fires when the intermediate buffer
    is read by nothing except the epilogue, since after fusion that buffer is
    never written.
  }];
  let dependentDialects = ["::mlir::coalesce::CoalesceDialect"];
}
def CoalesceLowerToLibrary : Pass<"coalesce-lower-to-library", "::mlir::ModuleOp"> {
  let summary = "Lower fused matmul ops to calls into the CUDA runtime wrapper";
  let description = [{
    Replaces each `coalesce.fused_matmul_epilogue` with a `func.call` to an
    `extern "C"` entry point selected by the op's epilogue attribute, and
    declares that entry point at module scope if it is not already present.
  }];
  let dependentDialects = ["::mlir::func::FuncDialect",
                           "::mlir::memref::MemRefDialect"];
}

#endif // COALESCE_PASS
