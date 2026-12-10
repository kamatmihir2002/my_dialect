#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"

// #include "llvm/ADT/SmallVector.h"

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include "mlir/Transforms/DialectConversion.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
/** LOWERINGS */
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

class lower_logaddexp : public OpConversionPattern<mydialect::dialect_logaddexp> {
  using OpConversionPattern<mydialect::dialect_logaddexp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_logaddexp logaddexp_op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */

    Location loc = logaddexp_op.getLoc();

    Value a = adaptor.getValueA();
    Value b = adaptor.getValueB();
    Value out = adaptor.getValueOut();

    ShapedType shapedType = llvm::cast<ShapedType>(a.getType());
    int64_t rank = shapedType.getRank();

    AffineMap idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap, 3> indexingMaps3 = {idMap, idMap, idMap};
    SmallVector<AffineMap, 2> indexingMaps2 = {idMap, idMap};

    linalg::ElementwiseKindAttr k_add = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::add);
    linalg::ElementwiseKindAttr k_abs = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::abs);
    linalg::ElementwiseKindAttr k_sub = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::sub);
    linalg::ElementwiseKindAttr k_negf = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::negf);
    linalg::ElementwiseKindAttr k_exp = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::exp);
    linalg::ElementwiseKindAttr k_log1p = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::log1p);
    linalg::ElementwiseKindAttr k_max_signed = linalg::ElementwiseKindAttr::get(rewriter.getContext(), linalg::ElementwiseKind::max_signed);

    // k = linalg elementwise max_signed a, b
    Value vb5 = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ SmallVector<Value>{a, b}, 
      /**outs*/ ValueRange(out),
      k_max_signed,
      rewriter.getAffineMapArrayAttr(indexingMaps3)
    ).getResult(0);

    // p = linalg elementwise sub a, b
    Value va1 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ SmallVector<Value>{a, b}, 
        /**outs*/ ValueRange(out),
        k_sub,
        rewriter.getAffineMapArrayAttr(indexingMaps3)
      ).getResult(0);

    // q = linalg elementwise abs p
    Value va2 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ ValueRange(va1), 
        /**outs*/ ValueRange(out),
        k_abs,
        rewriter.getAffineMapArrayAttr(indexingMaps2)
      ).getResult(0);
    
    // r = linalg elementwise negf q
     Value va3 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ ValueRange(va2), 
        /**outs*/ ValueRange(out),
        k_negf,
        rewriter.getAffineMapArrayAttr(indexingMaps2)
      ).getResult(0);

    // s = linalg elementwise exp r
    Value va4 = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ ValueRange(va3), 
      /**outs*/ ValueRange(out),
      k_exp,
      rewriter.getAffineMapArrayAttr(indexingMaps2)
    ).getResult(0);

    // u = linalg elementwise log1p t
    Value va5 = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ ValueRange(va4), 
      /**outs*/ ValueRange(out),
      k_log1p,
      rewriter.getAffineMapArrayAttr(indexingMaps2)
    ).getResult(0);

    

    // res = linalg elementwise add k, u
    Value resf = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ SmallVector<Value>{va5, vb5}, 
      /**outs*/ ValueRange(out),
      k_add,
      rewriter.getAffineMapArrayAttr(indexingMaps3)
    ).getResult(0);

    rewriter.replaceOp(logaddexp_op, resf);
    return success();
    // return rewriter.notifyMatchFailure(logaddexp_op, "is this even runing???");
  }
};

void add_lowerings_arith(RewritePatternSet& set) {
  set.add<lower_add>(set.getContext());
  set.add<lower_sub>(set.getContext());
  set.add<lower_muldiv_add>(set.getContext());
}

void add_lowerings_linalg(RewritePatternSet& set) {
  set.add<lower_logaddexp>(set.getContext());

}