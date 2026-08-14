//===- CoalesceTypes.cpp - Coalesce dialect types -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coalesce/CoalesceTypes.h"

#include "Coalesce/CoalesceDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir::coalesce;

#define GET_TYPEDEF_CLASSES
#include "Coalesce/CoalesceOpsTypes.cpp.inc"

void CoalesceDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Coalesce/CoalesceOpsTypes.cpp.inc"
      >();
}
