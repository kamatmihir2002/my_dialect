//ref: https://github.com/Jereshea/arithmetic-opt/blob/main/tools/arithmetic-opt.cpp

// #include "mlir/IR/DialectRegistry.h"

// #include "my_dialect/my_dialect_dialect.h"
// #include "my_dialect/my_dialect_ops.h"

    
// int main(int argc, char **argv) {
//   mlir::DialectRegistry registry;

//   mlir::registerAllDialects(registry);
//   mlir::registerAllPasses();
//   arithmetic::registerArithmeticOpsPasses();

//   registry.insert<mydialect::mydialect>();

//   mlir::MLIRContext context(registry);
 
// }

// Reference:
// https://github.com/llvm/llvm-project/blob/main/mlir/examples/standalone/standalone-opt/standalone-opt.cpp

// #include "my_dialect/my_dialect_lowering.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

// static mlir::PassRegistration<lower_mydialect_pass> mydialect_reg;

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;

  // 1. Register standard MLIR dialects
  mlir::registerAllDialects(registry);
  mlir::registerAllPasses();

  // 2. Register your custom dialect
  registry.insert<mydialect::mydialect>();

  // register pass
  mydialect::registerlower_mydialect_pass_to_arith();
  mydialect::registerlower_mydialect_pass_to_linalg();


  // 3. Launch the standard mlir-opt CLI loop
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Arithmetic optimizer driver\n", registry));
}