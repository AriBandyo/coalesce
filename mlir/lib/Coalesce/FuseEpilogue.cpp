//===- FuseEpilogue.cpp - Fuse matmul with elementwise consumer -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coalesce/CoalesceDialect.h"
#include "Coalesce/CoalesceOps.h"
#include "Coalesce/CoalescePasses.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::coalesce {
#define GEN_PASS_DEF_COALESCEFUSEEPILOGUE
#include "Coalesce/CoalescePasses.h.inc"

namespace {

/// Returns true if `buffer` is touched only by `consumer` and `producer`.
///
/// Fusion replaces the producer's write to `buffer` with a direct write to the
/// consumer's destination, so after fusion `buffer` is never written. Any other
/// reader would observe uninitialized memory, which makes the rewrite illegal.
static bool isExclusivelyConsumedBy(Value buffer, Operation *consumer,
                                    Operation *producer) {
  for (Operation *user : buffer.getUsers()) {
    if (user == consumer || user == producer)
      continue;
    // Any third party touching the buffer disqualifies the rewrite. We do not
    // distinguish reads from writes here: a second writer would also make the
    // fused result order-dependent.
    return false;
  }
  return true;
}

/// Returns the op that writes `buffer`, or null if there is not exactly one.
///
/// The buffer's defining op is the allocation, not the producer, so the
/// producer has to be found by walking users and asking which one writes it.
static MatmulOp findProducer(Value buffer, Operation *consumer) {
  MatmulOp found = nullptr;
  for (Operation *user : buffer.getUsers()) {
    if (user == consumer)
      continue;
    auto mm = dyn_cast<MatmulOp>(user);
    if (!mm || mm.getOut() != buffer)
      continue;
    if (found)
      return nullptr; // Two writers, ambiguous.
    found = mm;
  }
  return found;
}

struct FuseReluIntoMatmul : public OpRewritePattern<ReluOp> {
  using OpRewritePattern<ReluOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    Value buffer = relu.getInput();

    MatmulOp mm = findProducer(buffer, relu);
    if (!mm)
      return rewriter.notifyMatchFailure(relu, "no unique matmul producer");

    // Cross-block fusion would move the computation past control flow.
    if (mm->getBlock() != relu->getBlock())
      return rewriter.notifyMatchFailure(relu, "producer in a different block");

    // The matmul must come first; otherwise the relu reads a buffer this
    // matmul has not written yet.
    if (!mm->isBeforeInBlock(relu))
      return rewriter.notifyMatchFailure(relu, "producer does not dominate");

    if (!isExclusivelyConsumedBy(buffer, relu, mm))
      return rewriter.notifyMatchFailure(relu, "buffer has other users");

    rewriter.setInsertionPoint(mm);
    FusedMatmulEpilogueOp::create(
        rewriter, mm.getLoc(), mm.getLhs(), mm.getRhs(), relu.getOutput(),
        rewriter.getI32IntegerAttr(static_cast<int32_t>(EpilogueKind::Relu)));

    rewriter.eraseOp(relu);
    rewriter.eraseOp(mm);
    return success();
  }
};

struct CoalesceFuseEpilogue
    : public impl::CoalesceFuseEpilogueBase<CoalesceFuseEpilogue> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FuseReluIntoMatmul>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::coalesce