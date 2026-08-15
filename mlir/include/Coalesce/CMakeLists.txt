add_mlir_dialect(CoalesceOps coalesce)
add_mlir_doc(CoalesceDialect CoalesceDialect Coalesce/ -gen-dialect-doc)
add_mlir_doc(CoalesceOps CoalesceOps Coalesce/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS CoalesceOps.td)
mlir_tablegen(CoalesceEnums.h.inc -gen-enum-decls)
mlir_tablegen(CoalesceEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(CoalesceOpsAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=coalesce)
mlir_tablegen(CoalesceOpsAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=coalesce)
add_public_tablegen_target(MLIRCoalesceEnumsIncGen)

set(LLVM_TARGET_DEFINITIONS CoalescePasses.td)
mlir_tablegen(CoalescePasses.h.inc --gen-pass-decls)
add_public_tablegen_target(MLIRCoalescePassesIncGen)
