//===- Dialects.cpp - CAPI for dialects -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coalesce-c/Dialects.h"

#include "Coalesce/CoalesceDialect.h"
#include "Coalesce/CoalesceTypes.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Coalesce, coalesce,
                                      mlir::coalesce::CoalesceDialect)

MlirType mlirCoalesceCustomTypeGet(MlirContext ctx, MlirStringRef value) {
  return wrap(mlir::coalesce::CustomType::get(unwrap(ctx), unwrap(value)));
}

bool mlirCoalesceTypeIsACustomType(MlirType t) {
  return llvm::isa<mlir::coalesce::CustomType>(unwrap(t));
}

MlirTypeID mlirCoalesceCustomTypeGetTypeID() {
  return wrap(mlir::coalesce::CustomType::getTypeID());
}
