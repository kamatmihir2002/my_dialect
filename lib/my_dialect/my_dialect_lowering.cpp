#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"

class lower_add : public OpConversionPattern<mydialect::dialect_add> {
    using OpConversionPattern<mydialect::dialect_add>::OpConversionPattern;

    LogicalResult matchAndRewrite(
      mydialect::dialect_add op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    // Lowering implementation
    return success();
  }

};

class lower_sub : public OpConversionPattern<mydialect::dialect_sub> {
    using OpConversionPattern<mydialect::dialect_sub>::OpConversionPattern;

    LogicalResult matchAndRewrite(
      mydialect::dialect_sub op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    // Lowering implementation
    return success();
  }

};

class lower_mydialect_pass : public PassWrapper<lower_mydialect_pass, OperationPass<ModuleOp>> {
    void runOnOperation() override {

        MLIRContext *context = &getContext();

        RewritePatternSet patterns(context);

        patterns.add<lower_add>(context);
        patterns.add<lower_sub>(context);

        ConversionTarget target(*context);

        target.addLegalDialect<arith::ArithDialect>();

        // target.addIllegalOp<mydialect::dialect_add>();

        // 5. Execute conversion
        if (failed(applyPartialConversion(
                getOperation(),
                target,
                std::move(patterns)))) {

        signalPassFailure();
        }
    }
};