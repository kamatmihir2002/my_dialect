#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"

// #include "llvm/ADT/SmallVector.h"

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"


#include "mlir/Transforms/DialectConversion.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <type_traits>


using namespace mlir;


// iii, fff
template <typename dialect_operation> 
void OperandsResultSame(dialect_operation addop, Value v1, Value v2, Type* type_to_cast, int* ext_a, int* ext_b, int* trunc_result) {
  // integer + integer = integer

    static_assert(std::is_same_v<dialect_operation, mydialect::dialect_add> || std::is_same_v<dialect_operation, mydialect::dialect_sub>, "Only for add and sub ops");
    Type types[] = { v1.getType(),   v2.getType(), addop.getType()};

    unsigned widths[3];
    int max_i = 0;
    for (int i = 0; i < 3; i++) {
      widths[i] = types[i].getIntOrFloatBitWidth();
      if (types[i].getIntOrFloatBitWidth() > types[max_i].getIntOrFloatBitWidth()) {
        max_i = i;
      }
    }

    Type maxwidth_type = types[max_i];
    *type_to_cast = maxwidth_type;
    unsigned maxwidth = maxwidth_type.getIntOrFloatBitWidth();

    // extend arg1 if less
    if (maxwidth > widths[0])
      *ext_a = 1;

    // extend arg2 if less
    if (maxwidth > widths[1]) 
      *ext_b = 1;
      
    // truncate to result if result less than max width
    if (widths[2] < maxwidth) 
      *trunc_result = 1;
}

// ifi, fii, ffi
template <typename dialect_operation>
void OperandsResultDifferent(dialect_operation addop, Value vfloat, Value vint, Value res_values[2], int* cvt) {
  
  static_assert(std::is_same_v<dialect_operation, mydialect::dialect_add> || std::is_same_v<dialect_operation, mydialect::dialect_sub>, "Only for add and sub ops");
 
  // ffi
  if (isa<FloatType>(vint.getType()) && isa<FloatType>(vfloat.getType())) {
    // both are floats
    Value vf1 = vint;
    Value vf2 = vfloat;

    Value otherv = vf2;
    Value maxv = vf1;
    if (vf2.getType().getIntOrFloatBitWidth() > vf1.getType().getIntOrFloatBitWidth()) {
      maxv = vf2;
      otherv = vf1;
      *cvt = 1;
    }
    
    res_values[0] = maxv;
    res_values[1] = otherv;
  }
  else {
    if (isa<FloatType>(vint.getType())) {
      // if vint is a float, swap them
      Value t = vint;
      vint = vfloat;
      vfloat = t;
    }
    *cvt = 0;
    res_values[0] = vfloat;
    res_values[1] = vint;
  }
}
 
// TODO: iff, fif, iif

/** LOWERINGS */
class lower_add : public OpConversionPattern<mydialect::dialect_add> {
  using OpConversionPattern<mydialect::dialect_add>::OpConversionPattern;

  // any other options other than matchandrewrite
  LogicalResult matchAndRewrite(mydialect::dialect_add addop, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */

    Location loc = addop.getLoc();

    if (isa<IntegerType>(addop.getType())) {
      
      if (isa<IntegerType>(adaptor.getValueA().getType())
        && isa<IntegerType>(adaptor.getValueB().getType())
      ) {
          Value va = adaptor.getValueA();
          Value vb = adaptor.getValueB();
          int ext_a = 0, ext_b = 0, trunc_result = 0;
          Type type_to_cast;

          OperandsResultSame<mydialect::dialect_add>(addop, adaptor.getValueA(), adaptor.getValueB(), &type_to_cast, &ext_a,&ext_b, &trunc_result);
          
          if (ext_a)
            va = arith::ExtSIOp::create(rewriter, loc, type_to_cast, va);
          if (ext_b)
            vb = arith::ExtSIOp::create(rewriter, loc, type_to_cast, vb);

          Value vc = arith::AddIOp::create(rewriter, loc, va, vb);

          if (trunc_result)
            vc = arith::TruncIOp::create(rewriter, loc, addop.getType(), vc);
          
          rewriter.replaceOp(addop, vc);
          return success();
      } else if (isa<FloatType>(adaptor.getValueA().getType())
        || isa<FloatType>(adaptor.getValueB().getType())
      ) {
          Value res_values[2]; int cvt = 0;

          OperandsResultDifferent<mydialect::dialect_add>(addop, adaptor.getValueA(), adaptor.getValueB(), res_values, &cvt);
          
          Value va = res_values[1];
          
          if (cvt == 1) 
            va = arith::ExtFOp::create(rewriter, loc, res_values[0].getType(), res_values[1]);
          else 
            va = arith::SIToFPOp::create(rewriter, loc, res_values[0].getType(), res_values[1]);

          Value vb = arith::AddFOp::create(rewriter, loc, res_values[0], va);
          Value vc = arith::FPToSIOp::create(rewriter, loc, addop.getType(), vb);
  
          rewriter.replaceOp(addop, vc);
          return success();
      }
    }
    else {
      if (isa<FloatType>(adaptor.getValueA().getType()) 
      && isa<FloatType>(adaptor.getValueB().getType())) 
      {
        Value va = adaptor.getValueA();
        Value vb = adaptor.getValueB();
        int ext_a = 0, ext_b = 0, trunc_result = 0;
        Type type_to_cast;

        OperandsResultSame<mydialect::dialect_add>(addop, adaptor.getValueA(), adaptor.getValueB(), &type_to_cast, &ext_a,&ext_b, &trunc_result);
        
        if (ext_a) 
          va = arith::ExtFOp::create(rewriter, loc, type_to_cast, va);
    
        if (ext_b) 
          vb = arith::ExtFOp::create(rewriter, loc, type_to_cast, vb);

        Value vc = arith::AddFOp::create(rewriter, loc, va, vb);

        if (trunc_result) 
          vc = arith::TruncFOp::create(rewriter, loc, addop.getType(), vc);
        
        rewriter.replaceOp(addop, vc);
        return success();
      }
      else if (isa<IntegerType>(adaptor.getValueA().getType()) 
      && isa<IntegerType>(adaptor.getValueB().getType())) {
        Value va = arith::SIToFPOp::create(rewriter, loc, addop.getType(), adaptor.getValueA());
        Value vb = arith::SIToFPOp::create(rewriter, loc, addop.getType(), adaptor.getValueB());
        Value vc = arith::AddFOp::create(rewriter, loc, va, vb);
        rewriter.replaceOp(addop, vc);
        return success();
      }
      else {
        Value vfloat = adaptor.getValueA();
        Value vint = adaptor.getValueB();
        if (isa<FloatType>(vint.getType())) {
          Value t = vfloat;
          vfloat = vint;
          vint = t;
        }
        Type maxtype = addop.getType(); int truncate = 0;
        if (maxtype.getIntOrFloatBitWidth() < vfloat.getType().getIntOrFloatBitWidth()) {
          maxtype = vfloat.getType();
          truncate = 1;
        }
        Value va = arith::SIToFPOp::create(rewriter, loc, maxtype, vint);
        Value vb = vfloat;
        if (maxtype != vfloat.getType()) 
          vb = arith::ExtFOp::create(rewriter, loc, maxtype, vfloat);
        
        Value vc = arith::AddFOp::create(rewriter, loc, va, vb);

        if (maxtype != addop.getType())
          vc = arith::TruncFOp::create(rewriter, loc, addop.getType(), vc);
        rewriter.replaceOp(addop, vc);
        return success();
      }
    }
    return failure();
  }
};

class lower_sub : public OpConversionPattern<mydialect::dialect_sub> {
  using OpConversionPattern<mydialect::dialect_sub>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_sub subop, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */

    Location loc = subop.getLoc();

    if (isa<IntegerType>(subop.getType())) {
      
      if (isa<IntegerType>(adaptor.getValueA().getType())
        && isa<IntegerType>(adaptor.getValueB().getType())
      ) {
          Value va = adaptor.getValueA();
          Value vb = adaptor.getValueB();
          int ext_a = 0, ext_b = 0, trunc_result = 0;
          Type type_to_cast;

          OperandsResultSame<mydialect::dialect_sub>(subop, adaptor.getValueA(), adaptor.getValueB(), &type_to_cast, &ext_a,&ext_b, &trunc_result);
          
          if (ext_a)
            va = arith::ExtSIOp::create(rewriter, loc, type_to_cast, va);
          if (ext_b)
            vb = arith::ExtSIOp::create(rewriter, loc, type_to_cast, vb);

          Value vc = arith::SubIOp::create(rewriter, loc, va, vb);

          if (trunc_result)
            vc = arith::TruncIOp::create(rewriter, loc, subop.getType(), vc);
          
          rewriter.replaceOp(subop, vc);
          return success();
      } else if (isa<FloatType>(adaptor.getValueA().getType())
        || isa<FloatType>(adaptor.getValueB().getType())
      ) {
          Value res_values[2]; int cvt = 0;

          OperandsResultDifferent<mydialect::dialect_sub>(subop, adaptor.getValueA(), adaptor.getValueB(), res_values, &cvt);
          
          Value va = res_values[1];
          
          if (cvt == 1) 
            va = arith::ExtFOp::create(rewriter, loc, res_values[0].getType(), res_values[1]);
          else 
            va = arith::SIToFPOp::create(rewriter, loc, res_values[0].getType(), res_values[1]);

          Value vb = arith::SubFOp::create(rewriter, loc, res_values[0], va);
          Value vc = arith::FPToSIOp::create(rewriter, loc, subop.getType(), vb);
  
          rewriter.replaceOp(subop, vc);
          return success();
      }
    }
    else {
      if (isa<FloatType>(adaptor.getValueA().getType()) 
      && isa<FloatType>(adaptor.getValueB().getType())) 
      {
        Value va = adaptor.getValueA();
        Value vb = adaptor.getValueB();
        int ext_a = 0, ext_b = 0, trunc_result = 0;
        Type type_to_cast;

        OperandsResultSame<mydialect::dialect_sub>(subop, adaptor.getValueA(), adaptor.getValueB(), &type_to_cast, &ext_a,&ext_b, &trunc_result);
        
        if (ext_a) 
          va = arith::ExtFOp::create(rewriter, loc, type_to_cast, va);
    
        if (ext_b) 
          vb = arith::ExtFOp::create(rewriter, loc, type_to_cast, vb);

        Value vc = arith::SubFOp::create(rewriter, loc, va, vb);

        if (trunc_result) 
          vc = arith::TruncFOp::create(rewriter, loc, subop.getType(), vc);
        
        rewriter.replaceOp(subop, vc);
        return success();
      }
      else if (isa<IntegerType>(adaptor.getValueA().getType()) 
      && isa<IntegerType>(adaptor.getValueB().getType())) {
        Value va = arith::SIToFPOp::create(rewriter, loc, subop.getType(), adaptor.getValueA());
        Value vb = arith::SIToFPOp::create(rewriter, loc, subop.getType(), adaptor.getValueB());
        Value vc = arith::SubFOp::create(rewriter, loc, va, vb);
        rewriter.replaceOp(subop, vc);
        return success();
      }
      else {
        Value vfloat = adaptor.getValueA();
        Value vint = adaptor.getValueB();
        if (isa<FloatType>(vint.getType())) {
          Value t = vfloat;
          vfloat = vint;
          vint = t;
        }
        Type maxtype = subop.getType(); int truncate = 0;
        if (maxtype.getIntOrFloatBitWidth() < vfloat.getType().getIntOrFloatBitWidth()) {
          maxtype = vfloat.getType();
          truncate = 1;
        }
        Value va = arith::SIToFPOp::create(rewriter, loc, maxtype, vint);
        Value vb = vfloat;
        if (maxtype != vfloat.getType()) 
          vb = arith::ExtFOp::create(rewriter, loc, maxtype, vfloat);
        
        Value vc = arith::SubFOp::create(rewriter, loc, va, vb);

        if (maxtype != subop.getType())
          vc = arith::TruncFOp::create(rewriter, loc, subop.getType(), vc);
        rewriter.replaceOp(subop, vc);
        return success();
      }
    }
    return failure();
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

SmallVector<unsigned> Broadcast(SmallVector<unsigned> a, SmallVector<unsigned> b) {
 
  SmallVector<unsigned> larger_broadcast_array = a;
  SmallVector<unsigned> other = b;
  if (b.size() > larger_broadcast_array.size()) {
    larger_broadcast_array = b;
    other = a;
  }

  SmallVector<unsigned> c(larger_broadcast_array.size());

  unsigned ll = other.size();
  unsigned hl = c.size();

  for (size_t i = 0; i < hl - ll; i++) {
    c[i] = larger_broadcast_array[i];
  }

  for (size_t i = hl - ll; i < hl; i++) {
    c[i] = other[i - (hl - ll)];

    if (other[i - (hl - ll)] == 1)
      c[i] = larger_broadcast_array[i];
  }

  return c;
}

SmallVector<AffineExpr> BuildAffineExpression(SmallVector<unsigned> src, SmallVector<unsigned> dest, MLIRContext* context) {
  SmallVector<AffineExpr> aff_expression;

  SmallVector<unsigned> larger = src;
  SmallVector<unsigned> smaller = dest;
  if (dest.size() > larger.size()) {
    larger = dest;
    smaller = src;
  }
  unsigned hl = larger.size();
  unsigned ll = smaller.size();
  unsigned diff = hl - ll;
  for (unsigned i = 0; i < ll; i++) {
    unsigned d_idx = i + diff;

    if (src[i] == 1 && dest[d_idx] != 1 ) {
      aff_expression.push_back(getAffineConstantExpr(0, context));
    }
    else {
      aff_expression.push_back(getAffineDimExpr(d_idx, context));
    }
  }
  return aff_expression;
}

class lower_logaddexp : public OpConversionPattern<mydialect::dialect_logaddexp> {
  using OpConversionPattern<mydialect::dialect_logaddexp>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_logaddexp logaddexp_op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
    /** put rewrite here */

    Location loc = logaddexp_op.getLoc();

    Value a = adaptor.getValueA();
    Value b = adaptor.getValueB();

    // cast a to f32
    ShapedType shapedType = llvm::cast<ShapedType>(a.getType());
    SmallVector<unsigned> a_shape(shapedType.getShape());
    Type a_element_type = shapedType.getElementType();
    RankedTensorType rtt_a = RankedTensorType::get(shapedType.getShape(), rewriter.getF32Type());

    if (isa<IntegerType>(a_element_type)) {
      a = arith::SIToFPOp::create(rewriter, loc, rtt_a, a);
    }
    else {
      if (a_element_type.getIntOrFloatBitWidth() < 32)
        a = arith::ExtFOp::create(rewriter, loc, rtt_a, a);
      else if (a_element_type.getIntOrFloatBitWidth() > 32)
        a = arith::TruncFOp::create(rewriter, loc, rtt_a, a);
    }
    
    
    // cast b to f32
    shapedType = llvm::cast<ShapedType>(b.getType());
    SmallVector<unsigned> b_shape(shapedType.getShape());
    Type b_element_type = shapedType.getElementType();
    RankedTensorType rtt_b = RankedTensorType::get(shapedType.getShape(), rewriter.getF32Type());

    if (isa<IntegerType>(b_element_type)) {
      b = arith::SIToFPOp::create(rewriter, loc, rtt_b, b);
    }
    else {
      if (b_element_type.getIntOrFloatBitWidth() < 32)
        b = arith::ExtFOp::create(rewriter, loc, rtt_b, b);
      else if (b_element_type.getIntOrFloatBitWidth() > 32)
        b = arith::TruncFOp::create(rewriter, loc, rtt_b, b);
    }

    // get result type
    shapedType = llvm::cast<ShapedType>(logaddexp_op.getType());
    Type res_element_type = shapedType.getElementType();
    RankedTensorType rtt_res = RankedTensorType::get(shapedType.getShape(), res_element_type);

    SmallVector<unsigned> c_shape = Broadcast(a_shape, b_shape);
    SmallVector<int64_t> c_shape_i64(c_shape.begin(), c_shape.end());

    Value t_res = tensor::EmptyOp::create(rewriter, loc, c_shape_i64, rewriter.getF32Type());
    
    SmallVector<AffineExpr> ac_affine = BuildAffineExpression(a_shape, c_shape, getContext());
    SmallVector<AffineExpr> bc_affine = BuildAffineExpression(b_shape, c_shape, getContext());

    AffineMap acmap = AffineMap::get(c_shape.size(), 0, ac_affine, getContext());
    AffineMap bcmap = AffineMap::get(c_shape.size(), 0, bc_affine, getContext());
    
    AffineMap idmap = rewriter.getMultiDimIdentityMap(c_shape.size());
    
    SmallVector<AffineMap, 3> indexingMaps3 = {acmap, bcmap, idmap};
    SmallVector<AffineMap, 2> indexingMaps2 = {idmap, idmap};
    SmallVector<AffineMap, 2> id_indexingMaps3 = {idmap, idmap, idmap};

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
      /**outs*/ ValueRange(t_res),
      k_max_signed,
      rewriter.getAffineMapArrayAttr(indexingMaps3)
    ).getResult(0);

    // p = linalg elementwise sub a, b
    Value va1 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ SmallVector<Value>{a, b}, 
        /**outs*/ ValueRange(t_res),
        k_sub,
        rewriter.getAffineMapArrayAttr(indexingMaps3)
      ).getResult(0);

    // q = linalg elementwise abs p
    Value va2 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ ValueRange(va1), 
        /**outs*/ ValueRange(t_res),
        k_abs,
        rewriter.getAffineMapArrayAttr(indexingMaps2)
      ).getResult(0);
    
    // r = linalg elementwise negf q
     Value va3 = linalg::ElementwiseOp::create(rewriter, loc,
        /**ins*/ ValueRange(va2), 
        /**outs*/ ValueRange(t_res),
        k_negf,
        rewriter.getAffineMapArrayAttr(indexingMaps2)
      ).getResult(0);

    // s = linalg elementwise exp r
    Value va4 = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ ValueRange(va3), 
      /**outs*/ ValueRange(t_res),
      k_exp,
      rewriter.getAffineMapArrayAttr(indexingMaps2)
    ).getResult(0);

    // u = linalg elementwise log1p t
    Value va5 = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ ValueRange(va4), 
      /**outs*/ ValueRange(t_res),
      k_log1p,
      rewriter.getAffineMapArrayAttr(indexingMaps2)
    ).getResult(0);

    

    // res = linalg elementwise add k, u
    Value resf = linalg::ElementwiseOp::create(rewriter, loc,
      /**ins*/ SmallVector<Value>{va5, vb5}, 
      /**outs*/ ValueRange(t_res),
      k_add,
      rewriter.getAffineMapArrayAttr(id_indexingMaps3)
    ).getResult(0);

    if (res_element_type.getIntOrFloatBitWidth() < 32) {
      resf = arith::TruncFOp::create(rewriter, loc, rtt_res, resf);
    }

    if (res_element_type.getIntOrFloatBitWidth() > 32) {
      resf = arith::ExtFOp::create(rewriter, loc, rtt_res, resf);
    }

    rewriter.replaceOp(logaddexp_op, resf);
    return success();
    // return rewriter.notifyMatchFailure(logaddexp_op, "is this even runing???");
  }
};

class lower_special_entr : public OpConversionPattern<mydialect::dialect_special_entr> {
  using OpConversionPattern<mydialect::dialect_special_entr>::OpConversionPattern;

  LogicalResult matchAndRewrite(mydialect::dialect_special_entr special_entr_op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override {
  
    // create destination
    Location loc = special_entr_op.getLoc();
    RankedTensorType t_type = cast<RankedTensorType>(special_entr_op.getType());
    auto e_type = t_type.getElementType();
    unsigned t_rank = t_type.getRank();

    Value resv = tensor::EmptyOp::create(rewriter, loc, t_type.getShape(), e_type);
    
    AffineMap idMap = rewriter.getMultiDimIdentityMap(t_rank);

    SmallVector<AffineMap, 2> indexingMaps2 = {idMap, idMap};

    SmallVector<utils::IteratorType> iter_parallel(t_rank, utils::IteratorType::parallel);

    
    Value zero = arith::ConstantOp::create(rewriter, loc, rewriter.getFloatAttr(rewriter.getF32Type(), 0.0));
    
    llvm::APFloat neg_infinity = llvm::APFloat::getInf(rewriter.getF32Type().getFloatSemantics(), true);
    Value minus_inf = arith::ConstantOp::create(rewriter, loc, rewriter.getFloatAttr(rewriter.getF32Type(), neg_infinity));
        
    auto genop = linalg::GenericOp::create(rewriter, loc, 
      t_type, 
      adaptor.getValueA(), 
      resv, 
      indexingMaps2,
      iter_parallel,
      [&](OpBuilder& b, Location loc, ValueRange args) {
        Value X = args[0];

        if (isa<IntegerType>(X.getType())) {
          X = arith::SIToFPOp::create(b, loc, b.getF32Type(), X);
        }
        else {
          if(X.getType().getIntOrFloatBitWidth() < 32) {
            X = arith::ExtFOp::create(b, loc, b.getF32Type(), X);
          }
        }

        Value logX = math::LogOp::create(b, loc, X);
        Value XlogX = arith::MulFOp::create(b, loc, X, logX);
        Value _XlogX = arith::NegFOp::create(b, loc, XlogX);

        Value condLT_0 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, X, zero);
        Value condEQ_0 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, X, zero);

        Value f1 = arith::SelectOp::create(b, loc, condEQ_0, zero, _XlogX);
        Value res = arith::SelectOp::create(b, loc, condLT_0, minus_inf, f1);

        if (e_type.getIntOrFloatBitWidth() < 32) {
          res = arith::TruncFOp::create(b, loc, e_type, res);
        }
        linalg::YieldOp::create(b, loc, res); 
      }
    );
   
    rewriter.replaceOp(special_entr_op, genop.getResults());

    return success();
  }
};

void add_lowerings_arith(RewritePatternSet& set) {
  set.add<lower_add>(set.getContext());
  set.add<lower_sub>(set.getContext());
  set.add<lower_muldiv_add>(set.getContext());
}

void add_lowerings_linalg(RewritePatternSet& set) {
  set.add<lower_logaddexp>(set.getContext());
  set.add<lower_special_entr>(set.getContext());

}