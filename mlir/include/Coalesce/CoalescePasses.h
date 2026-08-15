//===- CoalescePasses.h - Coalesce passes  ------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef COALESCE_COALESCEPASSES_H
#define COALESCE_COALESCEPASSES_H

#include "Coalesce/CoalesceDialect.h"
#include "Coalesce/CoalesceOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <memory>

namespace mlir {
namespace coalesce {
#define GEN_PASS_DECL
#include "Coalesce/CoalescePasses.h.inc"

#define GEN_PASS_REGISTRATION
#include "Coalesce/CoalescePasses.h.inc"
} // namespace coalesce
} // namespace mlir

#endif
