add_mlir_public_c_api_library(CoalesceCAPI
  Dialects.cpp
  LINK_LIBS PUBLIC
  MLIRCoalesce
)
