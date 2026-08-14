//===- CoalesceDialect.td - Coalesce dialect -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COALESCE_DIALECT
#define COALESCE_DIALECT

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Coalesce dialect definition.
//===----------------------------------------------------------------------===//

def Coalesce_Dialect : Dialect {
    let name = "coalesce";
    let summary = "A coalesce out-of-tree MLIR dialect.";
    let description = [{
        This dialect is an example of an out-of-tree MLIR dialect designed to
        illustrate the basic setup required to develop MLIR-based tools without
        working inside of the LLVM source tree.
    }];
    let cppNamespace = "::mlir::coalesce";

    let useDefaultTypePrinterParser = 1;
    let extraClassDeclaration = [{
        void registerTypes();
    }];
}

//===----------------------------------------------------------------------===//
// Base coalesce operation definition.
//===----------------------------------------------------------------------===//

class Coalesce_Op<string mnemonic, list<Trait> traits = []> :
        Op<Coalesce_Dialect, mnemonic, traits>;

#endif // COALESCE_DIALECT
