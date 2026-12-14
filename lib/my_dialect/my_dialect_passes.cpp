#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace mydialect {
#define GEN_PASS_DEF_LOWER_MYDIALECT_PASS_TO_ARITH
#include "my_dialect/my_dialectPasses.h.inc"

#define GEN_PASS_DEF_LOWER_MYDIALECT_PASS_TO_LINALG
#include "my_dialect/my_dialectPasses.h.inc"
}

#include "my_dialect/my_dialect_passes.h"

class lower_mydialect_pass_to_arith : public mydialect::impl::lower_mydialect_pass_to_arithBase<lower_mydialect_pass_to_arith> {

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    ConversionTarget target(*context);

    // go through addLegalOps
    target.addLegalDialect<arith::ArithDialect>();
    // target.addLegalDialect<linalg::LinalgDialect>();
    // target.addLegalDialect<math::MathDialect>();
    // target.addLegalDialect<tensor::TensorDialect>();

    // target.addIllegalDialect<mydialect::mydialect>();
    
    target.addIllegalOp<mydialect::dialect_add>();
    target.addIllegalOp<mydialect::dialect_sub>();
    target.addIllegalOp<mydialect::dialect_muldiv_add>();

    // ^^ can be adIllegalDialect as well if the entire dialect is guaranteed to be converted.

    RewritePatternSet set(context);
    add_lowerings_arith(set);

    if (failed(applyPartialConversion(module, target, std::move(set))))
      signalPassFailure();
  }
};

class lower_mydialect_pass_to_linalg : public mydialect::impl::lower_mydialect_pass_to_linalgBase<lower_mydialect_pass_to_linalg> {

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    ConversionTarget target(*context);

    // go through addLegalOps
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<linalg::LinalgDialect>();
    target.addLegalDialect<math::MathDialect>();
    target.addLegalDialect<tensor::TensorDialect>();

    target.addIllegalOp<mydialect::dialect_logaddexp>();
    target.addIllegalOp<mydialect::dialect_special_entr>();
    // ^^ can be adIllegalDialect as well if the entire dialect is guaranteed to be converted.

    RewritePatternSet set(context);
    add_lowerings_arith(set);
    add_lowerings_linalg(set);

    // why partialconversion instead of others
    if (failed(applyPartialConversion(module, target, std::move(set))))
      signalPassFailure();
  }
};
