//===- CoalesceOps.h - Coalesce dialect ops -----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_COALESCEOPS_H
#define COALESCE_COALESCEOPS_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Coalesce/CoalesceEnums.h.inc"

#define GET_OP_CLASSES
#include "Coalesce/CoalesceOps.h.inc"

#endif // COALESCE_COALESCEOPS_H
