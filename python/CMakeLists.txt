include(AddMLIRPython)

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=${MLIR_PYTHON_PACKAGE_PREFIX}.")

declare_mlir_python_sources(mydialectPythonSources)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT mydialectPythonSources
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mlir_mydialect"
  TD_FILE dialects/my_dialect_ops.td
  SOURCES
    dialects/my_dialect_nanobind.py
  DIALECT_NAME mydialect)

declare_mlir_python_extension(mydialectPythonSources.NanobindExtension
  MODULE_NAME _mydialectDialectsNanobind
  ADD_TO_PARENT mydialectPythonSources
  SOURCES
    my_dialect_extension_nanobind.cpp
  EMBED_CAPI_LINK_LIBS
    my_dialectCAPI
)

add_mlir_python_common_capi_library(mydialectPythonCAPI
  INSTALL_COMPONENT mydialectPythonModules
  INSTALL_DESTINATION "${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}/_mlir_libs"
  OUTPUT_DIRECTORY "${MLIR_BINARY_DIR}/${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../../.."
  DECLARED_SOURCES
    mydialectPythonSources
    MLIRPythonSources.Core
    MLIRPythonExtension.RegisterEverything
    MLIRPythonSources.ExecutionEngine
)

add_mlir_python_modules(mydialectPythonModules
  ROOT_PREFIX "${MLIR_BINARY_DIR}/${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}"
  INSTALL_PREFIX "${MLIR_BINDINGS_PYTHON_INSTALL_PREFIX}"
  DECLARED_SOURCES
    mydialectPythonSources
    MLIRPythonSources.Core
    MLIRPythonExtension.RegisterEverything
    MLIRPythonSources.ExecutionEngine
    
    COMMON_CAPI_LINK_LIBS
    mydialectPythonCAPI
)
