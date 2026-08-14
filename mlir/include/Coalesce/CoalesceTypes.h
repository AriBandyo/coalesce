//===- CoalesceTypes.h - Coalesce dialect types -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_COALESCETYPES_H
#define COALESCE_COALESCETYPES_H

#include "mlir/IR/BuiltinTypes.h"

#define GET_TYPEDEF_CLASSES
#include "Coalesce/CoalesceOpsTypes.h.inc"

#endif // COALESCE_COALESCETYPES_H
