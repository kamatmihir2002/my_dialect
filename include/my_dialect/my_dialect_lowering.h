#ifndef MYDIALECT_LOWERING
#define MYDIALECT_LOWERING


#include "mlir/Pass/Pass.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
class lower_mydialect_pass : public PassWrapper<lower_mydialect_pass, OperationPass<ModuleOp>> {
    void runOnOperation() override;
    llvm::StringRef getArgument() const final {return "mydialect-to-arith";}
    void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
  }
};

#endif