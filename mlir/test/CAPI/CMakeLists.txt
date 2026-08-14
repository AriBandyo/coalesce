# Here we create a single aggregate shared library with the parts of the CAPI
# that we want to bundle together. Then we link a simple C executable
# against it to demonstrate that it does have the fully self contained
# core MLIR library and our own coalesce dialect.
add_mlir_aggregate(CoalesceCAPITestLib
  SHARED
  EMBED_LIBS
  MLIRCAPIIR
  MLIRCAPIArith
  CoalesceCAPI
)

add_llvm_executable(coalesce-capi-test
  coalesce-capi-test.c
)
llvm_update_compile_flags(coalesce-capi-test)
target_link_libraries(coalesce-capi-test
  PRIVATE CoalesceCAPITestLib)
