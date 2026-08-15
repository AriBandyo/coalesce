add_mlir_dialect_library(MLIRCoalesce
        CoalesceTypes.cpp
        CoalesceDialect.cpp
        CoalesceOps.cpp
        CoalescePasses.cpp
        FuseEpilogue.cpp
        LowerToLibrary.cpp

        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/Coalesce

        DEPENDS
        MLIRCoalesceOpsIncGen
        MLIRCoalesceEnumsIncGen
        MLIRCoalescePassesIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRInferTypeOpInterface
        MLIRFuncDialect
        MLIRMemRefDialect
        MLIRTransforms
        )