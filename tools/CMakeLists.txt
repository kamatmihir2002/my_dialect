set(LIBS
    MLIRmydialect
    MLIROptLib
    MLIRRegisterAllDialects
    MLIRRegisterAllPasses
  )
add_llvm_executable(reg_test_opt register_test_opt.cpp)

llvm_update_compile_flags(reg_test_opt)
target_link_libraries(reg_test_opt PRIVATE ${LIBS})

mlir_check_all_link_libraries(reg_test_opt)