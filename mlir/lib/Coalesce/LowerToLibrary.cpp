//===- LowerToLibrary.cpp - Lower fused ops to library calls ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coalesce/CoalesceDialect.h"
#include "Coalesce/CoalesceOps.h"
#include "Coalesce/CoalescePasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"

namespace mlir::coalesce {
#define GEN_PASS_DEF_COALESCELOWERTOLIBRARY
#include "Coalesce/CoalescePasses.h.inc"

namespace {

/// Maps an epilogue kind to the runtime entry point that implements it.
///
/// Adding a new epilogue is a case here plus a case in the enum, which is the
/// reason the epilogue is an attribute on one op rather than a distinct op per
/// elementwise function.
static StringRef entryPointFor(EpilogueKind kind) {
  switch (kind) {
  case EpilogueKind::None:
    return "coalesce_matmul";
  case EpilogueKind::Relu:
    return "coalesce_matmul_relu";
  }
  llvm_unreachable("unhandled epilogue kind");
}

/// Declares `name` at module scope if it is not already declared.
static func::FuncOp declareEntryPoint(ModuleOp module, StringRef name,
                                      TypeRange argTypes) {
  if (auto existing = module.lookupSymbol<func::FuncOp>(name))
    return existing;

  OpBuilder builder(module.getBodyRegion());
  builder.setInsertionPointToStart(module.getBody());

  auto type = builder.getFunctionType(argTypes, {});
  auto decl = func::FuncOp::create(builder, module.getLoc(), name, type);
  decl.setPrivate();
  return decl;
}

struct CoalesceLowerToLibrary
    : public impl::CoalesceLowerToLibraryBase<CoalesceLowerToLibrary> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Collect first, rewrite after. Erasing ops during a walk invalidates the
    // iterator.
    SmallVector<FusedMatmulEpilogueOp> targets;
    module.walk([&](FusedMatmulEpilogueOp op) { targets.push_back(op); });

    for (FusedMatmulEpilogueOp op : targets) {
      auto kind = static_cast<EpilogueKind>(op.getEpilogue().getZExtValue());
      StringRef name = entryPointFor(kind);

      SmallVector<Value> args{op.getLhs(), op.getRhs(), op.getOut()};
      SmallVector<Type> argTypes{args[0].getType(), args[1].getType(),
                                 args[2].getType()};

      func::FuncOp callee = declareEntryPoint(module, name, argTypes);

      OpBuilder builder(op);
      func::CallOp::create(builder, op.getLoc(), callee, args);
      op.erase();
    }
  }
};

} // namespace
} // namespace mlir::coalesce