    add_mlir_public_c_api_library(my_dialectCAPI
  Dialects.cpp
  Passes.cpp
  LINK_LIBS PUBLIC
    MLIRmy_dialect
    MLIRRegisterAllDialects
    MLIRRegisterAllPasses
)
