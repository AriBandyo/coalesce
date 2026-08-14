llvm_canonicalize_cmake_booleans(
        MLIR_ENABLE_BINDINGS_PYTHON
)

configure_lit_site_cfg(
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
        ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
        MAIN_CONFIG
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(COALESCE_TEST_DEPENDS
        FileCheck not
        coalesce-capi-test
        coalesce-opt
        coalesce-translate
        )
if(NOT WIN32)
endif()
if(MLIR_ENABLE_BINDINGS_PYTHON)
  list(APPEND COALESCE_TEST_DEPENDS CoalescePythonModules)
endif()

add_lit_testsuite(check-coalesce "Running the coalesce regression tests"
        ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${COALESCE_TEST_DEPENDS}
        )
set_target_properties(check-coalesce PROPERTIES FOLDER "Tests")

add_lit_testsuites(COALESCE ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${COALESCE_TEST_DEPENDS})

add_subdirectory(CAPI)
