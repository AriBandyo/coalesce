add_mlir_dialect(CoalesceOps coalesce)
add_mlir_doc(CoalesceDialect CoalesceDialect Coalesce/ -gen-dialect-doc)
add_mlir_doc(CoalesceOps CoalesceOps Coalesce/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS CoalescePasses.td)
mlir_tablegen(CoalescePasses.h.inc --gen-pass-decls)
add_public_tablegen_target(MLIRCoalescePassesIncGen)
