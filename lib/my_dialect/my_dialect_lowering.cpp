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

  // any other options other than matchandrewrite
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

/**
Are there other options other than overriding matchAndRewrite for patterns?
Yes. We can generate rewrite patterns through td file definition as well, by inheriting from Pat<source, result>
Why do we use applyPartialConversion in this case, not applyFullConversion or any other patterns?
partial conversion = convert until illegal dialect/op found
full conversion = convert if and only if all the result dialects/ops are explicitly marked legal.

That is why in this case the partial conversion is used. because we are lowering only our dialect to arith, while keeping others same. If we want to convert a collection of dialects/ops EXPLICITLY to another set of dialects/ops, we would use full conversion, e.g. generally at the end of the pipeline, converting to llvm dialect
Is marking legality and illegality for dialects and ops mandatory?
For a partial conversion it is not mandatory. however, applying partial converison on empty target won't really do anything. For a full conversion it is mandatory. Because it explicitly converts to target dialects, having an empty target would fail on fullconversion

Are there other options other than overriding matchAndRewrite for patterns?

Why do we use applyPartialConversion in this case, not applyFullConversion or any other patterns?

Is marking legality and illegality for dialects and ops mandatory?

*/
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

    // sub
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

class lower_muldiv_add : public OpConversionPattern<mydialect::dialect_muldiv_add> {
  using OpConversionPattern<mydialect::dialect_muldiv_add>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_muldiv_add mdop, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */
    

    // this is quite straightforward, extend all args to i32 if not already

    // because the attribute type is i32, all calculations have to be in i32.

    Location loc = mdop.getLoc();
    Type final_type = mdop.getType();
    
    IntegerAttr def_val = adaptor.getDefValAttr();
    Type attr_i32 =  def_val.getType();
    Value vc = arith::ConstantOp::create(rewriter, loc, attr_i32, def_val);
    
    Value v1 = adaptor.getValueA();
    Value v2 = adaptor.getValueB();

    if (v1.getType().getIntOrFloatBitWidth() != 32) {
      v1 = arith::ExtSIOp::create(rewriter, loc, attr_i32, v1);
    }
    
    if (v2.getType().getIntOrFloatBitWidth() != 32) {
      v2 = arith::ExtSIOp::create(rewriter, loc, attr_i32, v2);
    }

    Value v4 = arith::MulIOp::create(rewriter, loc, v1, v2);
    Value v5 = arith::DivSIOp::create(rewriter, loc, v4, vc);

    Value v6 = v5;
    
    if (Value optVal3 = adaptor.getOpt()) {
      if (optVal3.getType().getIntOrFloatBitWidth() != 32) {
        optVal3 = arith::ExtSIOp::create(rewriter, loc, attr_i32, optVal3);
      }

      v6 = arith::AddIOp::create(rewriter, loc, v5, optVal3);
    }
    
    if (final_type.getIntOrFloatBitWidth() != 32) {
      v6 = arith::TruncIOp::create(rewriter, loc, final_type, v6);
    }

    rewriter.replaceOp(mdop, v6);
    return success();
  }
};

void add_lowerings(RewritePatternSet& set) {
  set.add<lower_add>(set.getContext());
  set.add<lower_sub>(set.getContext());
  set.add<lower_muldiv_add>(set.getContext());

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

    // go through addLegalOps
    target.addLegalDialect<arith::ArithDialect>();

    target.addIllegalDialect<mydialect::mydialect>();
    
    // target.addIllegalOp<mydialect::dialect_add>();
    // target.addIllegalOp<mydialect::dialect_sub>();
    // target.addIllegalOp<mydialect::dialect_muldiv_add>();

    // ^^ can be adIllegalDialect as well if the entire dialect is guaranteed to be converted.

    RewritePatternSet set(context);
    add_lowerings(set);

    // why partialconversion instead of others
    if (failed(applyPartialConversion(module, target, std::move(set))))
      signalPassFailure();
  }
};
