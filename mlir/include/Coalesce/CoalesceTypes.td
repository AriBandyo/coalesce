//===- CoalesceTypes.td - Coalesce dialect types -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_TYPES
#define COALESCE_TYPES

include "mlir/IR/AttrTypeBase.td"
include "Coalesce/CoalesceDialect.td"

//===----------------------------------------------------------------------===//
// Coalesce type definitions
//===----------------------------------------------------------------------===//

class Coalesce_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Coalesce_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Coalesce_CustomType : Coalesce_Type<"Custom", "custom"> {
    let summary = "Coalesce custom type";
    let description = "Custom type in coalesce dialect";
    let parameters = (ins StringRefParameter<"the custom value">:$value);
    let assemblyFormat = "`<` $value `>`";
}

#endif // COALESCE_TYPES
