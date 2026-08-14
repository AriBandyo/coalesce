//===- Dialects.h - CAPI for dialects -----------------------------*- C -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_C_DIALECTS_H
#define COALESCE_C_DIALECTS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Coalesce, coalesce);

MLIR_CAPI_EXPORTED MlirType mlirCoalesceCustomTypeGet(MlirContext ctx,
                                                        MlirStringRef value);

MLIR_CAPI_EXPORTED bool mlirCoalesceTypeIsACustomType(MlirType t);

MLIR_CAPI_EXPORTED MlirTypeID mlirCoalesceCustomTypeGetTypeID(void);

#ifdef __cplusplus
}
#endif

#endif // COALESCE_C_DIALECTS_H
