cmake_minimum_required(VERSION 3.20.0)
project(my_dialect LANGUAGES CXX C)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

set(CMAKE_CXX_STANDARD 17)

find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(MYDIALECT_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(MYDIALECT_BINARY_DIR ${PROJECT_BINARY_DIR})
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${MYDIALECT_SOURCE_DIR}/include)
include_directories(${MYDIALECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})

add_subdirectory(include/my_dialect)
add_subdirectory(lib/my_dialect)
add_subdirectory(lib/CAPI)

if(MLIR_ENABLE_BINDINGS_PYTHON)
  message(STATUS "Enabling Python API")
 
  if(NOT MLIR_PYTHON_PACKAGE_PREFIX)
    set(MLIR_PYTHON_PACKAGE_PREFIX "mlir_mydialect" CACHE STRING "" FORCE)
  endif()
  if(NOT MLIR_BINDINGS_PYTHON_NB_DOMAIN)
    set(MLIR_BINDINGS_PYTHON_NB_DOMAIN "mlir_mydialect" CACHE STRING "" FORCE)
  endif()
  if(NOT MLIR_BINDINGS_PYTHON_INSTALL_PREFIX)
    set(MLIR_BINDINGS_PYTHON_INSTALL_PREFIX "python_packages/mydialect/${MLIR_PYTHON_PACKAGE_PREFIX}" CACHE STRING "" FORCE)
  endif()
  find_package(Python 3.10 EXACT REQUIRED COMPONENTS Interpreter Development.Module REQUIRED)    
  find_package(nanobind CONFIG REQUIRED HINTS "/home/mcw/.local/lib/python3.10/site-packages/nanobind/cmake")
  add_subdirectory(python)
endif()

add_subdirectory(tools)


enable_testing()
add_subdirectory(tests)
# add_test(NAME mlir-test-2 COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/muldivadd_no_opt_no_def.mlir)
# add_test(NAME mlir-test-3 COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/muldivadd_no_opt_with_def.mlir)
# add_test(NAME mlir-test-4 COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/muldivadd_with_opt_no_def.mlir)
#add_test(NAME mlir-test-5 COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/muldivadd_with_opt_with_def.mlir)
#add_test(NAME mlir-test-check-lowering-pass-registration 
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/muldivadd_with_opt_with_def.mlir --help | grep mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-same-types 
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_result_sametype.mlir --mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-args-same-type-result-trunc
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_result_trunc.mlir --mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-args-same-type-result-ext
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_result_ext.mlir --mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-args-extend-result-same
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_arg_ext_result_same.mlir --mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-args-extend-result-trunc
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_arg_result_trunc.mlir --mydialect-to-arith)
#add_test(NAME mlir-test-add-cast-args-result-both-ext
#    COMMAND ${PROJECT_BINARY_DIR}/bin/reg_test_opt ${PROJECT_SOURCE_DIR}/tests/add_arg_ext_result_ext.mlir --mydialect-to-arith)
