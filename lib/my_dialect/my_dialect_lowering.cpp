#include "mlir/IR/PatternMatch.h"

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"

/**

Lowerings defined here:

*/

using namespace mlir;

class lower_add : public OpConversionPattern<mydialect::dialect_add> {
  using OpConversionPattern<mydialect::dialect_add>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_add addop, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */
    
    Location loc = addop.getLoc();

    // get the largest width and types of all
    Value v1 = adaptor.getValueA();
    Value v2 = adaptor.getValueB();

    Type t1 = v1.getType();
    Type t2 = v2.getType();
    Type tres = addop.getType();

    
    unsigned w1 = t1.getIntOrFloatBitWidth();
    unsigned w2 = t2.getIntOrFloatBitWidth();
    unsigned wres = tres.getIntOrFloatBitWidth();

    // (a > b)? (a > c)? a:c : (b > c)? b:c
    // store both the max width and the type with the max width
    Type maxwidth_type;
    unsigned maxwidth = 0;

    if (w1 > w2) {
      if (w1 > wres) {
        maxwidth = w1;
        maxwidth_type = t1;
      }
      else {
        maxwidth = wres;
        maxwidth_type = tres;
      }
    }
    else {
      if (w2 > wres) {
        maxwidth = w2;
        maxwidth_type = t2;
      }
      else {
        maxwidth = wres;
        maxwidth_type = tres;
      }
    }


    // extend arg1 if less
    if (maxwidth > w1) {
      v1 = arith::ExtSIOp::create(rewriter, loc, maxwidth_type, v1);
    }

    // extend arg2 if less
    if (maxwidth > w2) {
      v2 = arith::ExtSIOp::create(rewriter, loc, maxwidth_type, v2);
    }

    // add
    Value v3 = arith::AddIOp::create(rewriter, loc, v1, v2);
    
    // truncate to result if result less than max width
    if (wres < maxwidth) {
      v3 = arith::TruncIOp::create(rewriter, loc, tres, v3);
    }
    if (wres > maxwidth) {
      v3 = arith::ExtSIOp::create(rewriter, loc, tres, v3);
    }

    rewriter.replaceOp(addop, v3);
    
    return success();
  }
};

class lower_sub : public OpConversionPattern<mydialect::dialect_sub> {
  using OpConversionPattern<mydialect::dialect_sub>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_sub subop, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */
    
    Location loc = subop.getLoc();

    // get the largest width and types of all
    Value v1 = adaptor.getValueA();
    Value v2 = adaptor.getValueB();

    Type t1 = v1.getType();
    Type t2 = v2.getType();
    Type tres = subop.getType();

    
    unsigned w1 = t1.getIntOrFloatBitWidth();
    unsigned w2 = t2.getIntOrFloatBitWidth();
    unsigned wres = tres.getIntOrFloatBitWidth();

    // (a > b)? (a > c)? a:c : (b > c)? b:c
    // store both the max width and the type with the max width
    Type maxwidth_type;
    unsigned maxwidth = 0;

    if (w1 > w2) {
      if (w1 > wres) {
        maxwidth = w1;
        maxwidth_type = t1;
      }
      else {
        maxwidth = wres;
        maxwidth_type = tres;
      }
    }
    else {
      if (w2 > wres) {
        maxwidth = w2;
        maxwidth_type = t2;
      }
      else {
        maxwidth = wres;
        maxwidth_type = tres;
      }
    }


    // extend arg1 if less
    if (maxwidth > w1) {
      v1 = arith::ExtSIOp::create(rewriter, loc, maxwidth_type, v1);
    }

    // extend arg2 if less
    if (maxwidth > w2) {
      v2 = arith::ExtSIOp::create(rewriter, loc, maxwidth_type, v2);
    }

    // add
    Value v3 = arith::SubIOp::create(rewriter, loc, v1, v2);
    
    // truncate to result if result less than max width
    if (wres < maxwidth) {
      v3 = arith::TruncIOp::create(rewriter, loc, tres, v3);
    }
    if (wres > maxwidth) {
      v3 = arith::ExtSIOp::create(rewriter, loc, tres, v3);
    }

    rewriter.replaceOp(subop, v3);
    
    return success();
  }
};

void add_lowerings(RewritePatternSet& set) {
  set.add<lower_add>(set.getContext());
  set.add<lower_sub>(set.getContext());
}


/**

Actual function to run lowering defined below, after including .h.inc:

*/

namespace mydialect {
#define GEN_PASS_DEF_LOWER_MYDIALECT_PASS
#include "my_dialect/my_dialectPasses.h.inc"
}

class lower_mydialect_pass : public mydialect::impl::lower_mydialect_passBase<lower_mydialect_pass> {

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    ModuleOp module = getOperation();

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect>();
    target.addIllegalOp<mydialect::dialect_add>();
    target.addIllegalOp<mydialect::dialect_sub>();

    // ^^ can be adIllegalDialect as well if the entire dialect is guaranteed to be converted.

    RewritePatternSet set(context);
    add_lowerings(set);
    if (failed(applyPartialConversion(module, target, std::move(set))))
      signalPassFailure();
  }
};
