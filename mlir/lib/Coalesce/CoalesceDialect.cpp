//===- CoalesceDialect.cpp - Coalesce dialect ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coalesce/CoalesceDialect.h"
#include "Coalesce/CoalesceOps.h"
#include "Coalesce/CoalesceTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::coalesce;

#include "Coalesce/CoalesceOpsDialect.cpp.inc"
#include "Coalesce/CoalesceEnums.cpp.inc"

//===----------------------------------------------------------------------===//
// Coalesce dialect.
//===----------------------------------------------------------------------===//

void CoalesceDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Coalesce/CoalesceOps.cpp.inc"
      >();
  registerTypes();
}
