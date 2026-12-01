add_mlir_dialect(my_dialect mydialect)

set(LLVM_TARGET_DEFINITIONS my_dialect.td)
mlir_tablegen(my_dialectPasses.h.inc -gen-pass-decls -name mydialect)
add_public_tablegen_target(MLIRmy_dialectPassesIncGen)