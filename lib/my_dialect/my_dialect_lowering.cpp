#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "my_dialect/my_dialect_lowering.h"
#include <cstdio>

using namespace mlir;

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"

class lower_add : public OpConversionPattern<mydialect::dialect_add> {
    using OpConversionPattern<mydialect::dialect_add>::OpConversionPattern;

    LogicalResult matchAndRewrite(
      mydialect::dialect_add op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    
    
    unsigned int v1_w = 0, vres_w = 0;
    Value v1 = adaptor.getValueA();
    auto i1 = dyn_cast<IntegerType>(v1.getType());
    if (i1) {
      v1_w = i1.getWidth();
    }
    
    Value v2 = adaptor.getValueB();


    Value vres = op.getValueRes();
    auto i2 = dyn_cast<IntegerType>(vres.getType());

    if (i2) {
      vres_w = i2.getWidth();
    }

    Location loc = op.getLoc();

    if (vres_w > v1_w) {
      Value vcast_1 = arith::ExtUIOp::create(rewriter, loc, i2, v1);
      Value vcast_2 = arith::ExtUIOp::create(rewriter, loc, i2, v2);
      Value vadd = arith::AddIOp::create(rewriter, loc,  vcast_1, vcast_2);
      rewriter.replaceOp(op, vadd);
    }
    else if (vres_w < v1_w) {
      Value vadd = arith::AddIOp::create(rewriter, loc, v1, v2);
      Value vtrunc = arith::TruncIOp::create(rewriter, loc, i2, vadd);
      rewriter.replaceOp(op, vtrunc);
    }
    else {
      rewriter.replaceOp(op, 
        arith::AddIOp::create(rewriter, loc, v1, v2));
    }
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
     
    unsigned int v1_w = 0, vres_w = 0;
    Value v1 = adaptor.getValueA();
    auto i1 = dyn_cast<IntegerType>(v1.getType());
    if (i1) {
      v1_w = i1.getWidth();
    }
    
    Value v2 = adaptor.getValueB();


    Value vres = op.getValueRes();
    auto i2 = dyn_cast<IntegerType>(vres.getType());

    if (i2) {
      vres_w = i2.getWidth();
    }

    Location loc = op.getLoc();

    if (vres_w > v1_w) {
      Value vcast_1 = arith::ExtUIOp::create(rewriter, loc, i2, v1);
      Value vcast_2 = arith::ExtUIOp::create(rewriter, loc, i2, v2);
      Value vadd = arith::SubIOp::create(rewriter, loc,  vcast_1, vcast_2);
      rewriter.replaceOp(op, vadd);
    }
    else if (vres_w < v1_w) {
      Value vadd = arith::SubIOp::create(rewriter, loc, v1, v2);
      Value vtrunc = arith::TruncIOp::create(rewriter, loc, i2, vadd);
      rewriter.replaceOp(op, vtrunc);
    }
    else {
      rewriter.replaceOp(op, 
        arith::SubIOp::create(rewriter, loc, v1, v2));
    }
    return success();
 }
  

};

void lower_mydialect_pass::runOnOperation() {

    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);

    patterns.add<lower_add>(context);
    patterns.add<lower_sub>(context);

    ConversionTarget target(*context);

    target.addLegalDialect<arith::ArithDialect>();

    target.addIllegalOp<mydialect::dialect_add>();
    target.addIllegalOp<mydialect::dialect_sub>();
    // 5. Execute conversion
    if (failed(applyPartialConversion(
            getOperation(),
            target,
            std::move(patterns)))) {

    signalPassFailure();
    }
}
