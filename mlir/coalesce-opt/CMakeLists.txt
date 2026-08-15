set(LIBS
    MLIRArithDialect
    MLIRMemRefDialect
    MLIROptLib
    MLIRRegisterAllDialects
    MLIRRegisterAllPasses
    MLIRCoalesce
  )
add_llvm_executable(coalesce-opt coalesce-opt.cpp)

llvm_update_compile_flags(coalesce-opt)
target_link_libraries(coalesce-opt PRIVATE ${LIBS})

mlir_check_all_link_libraries(coalesce-opt)
