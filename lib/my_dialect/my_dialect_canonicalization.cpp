
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Matchers.h"

// #include "llvm/ADT/SmallVector.h"

#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;

/**
FOLDING
*/

/** ADD op canonicalization + folding */

/**
Folding: restricted type of canonicalization that does not allow new ops to be created
and only allows the current op to be replaced.

useful for canonicalizations of ops like a + 0 or a * 1 to just a

also useful for compile time constant operations (compile time add and sub in this case)

If multiple results, fold method has this form:

LogicalResult MyOp::fold(FoldAdaptor adaptor,
                         SmallVectorImpl<OpFoldResult> &results) {
  ...
}

*/

OpFoldResult mydialect::dialect_add::fold(FoldAdaptor adaptor) {
  IntegerAttr a = dyn_cast_or_null<IntegerAttr>(adaptor.getValueA());
  
  IntegerAttr b = dyn_cast_or_null<IntegerAttr>(adaptor.getValueB());
  
  if (b) {
    if (b.getValue().isZero())
      return getValueA();
  }

  if (a && b) {
    unsigned max_width = std::max(a.getValue().getBitWidth(), b.getValue().getBitWidth());
    return IntegerAttr::get(getType(), a.getValue().sext(max_width) + b.getValue().sext(max_width));
  }

  return {};
}

static LogicalResult AddAddConstantExpr(mydialect::dialect_add addop, PatternRewriter& rewriter) {

  // (a + c1) + c2 -> a + (c1 + c2)

  // CASE 1:
  // mydialect.add a, c1
  // mydialect.add res, c2

  // arith.constant (c1+c2)
  // mydialect.add a, c1pc2
  Location loc = addop.getLoc();

  Type restype = addop.getValueRes().getType();
  Value c1const = addop.getValueB();
  mydialect::dialect_add op1_add = addop.getValueA().getDefiningOp<mydialect::dialect_add>();
  
  if (!op1_add) {
    return failure();
  }

  Value v1 = op1_add.getValueA();
  Value c2const = op1_add.getValueB();
  IntegerAttr c1Attr;
  IntegerAttr c2Attr;
  if (!matchPattern(c1const, m_Constant(&c1Attr))) {
    return failure();
  }

  if (!matchPattern(c2const, m_Constant(&c2Attr))) {
    return failure();
  }

  APInt c1 = c1Attr.getValue();
  APInt c2 = c2Attr.getValue();
  unsigned max_width = std::max(c1.getBitWidth(), c2.getBitWidth());
  Type maxwidth_type;
  if (c1.getBitWidth() != max_width) {
    c1 = c1.sext(max_width);
    maxwidth_type = c2Attr.getType();
  }

  if (c2.getBitWidth() != max_width) {
    c2 = c2.sext(max_width);
    maxwidth_type = c1Attr.getType();
  }

  APInt cres = c1 + c2;
  
  IntegerAttr iattr = IntegerAttr::get(maxwidth_type, cres.getSExtValue());
  Value v = arith::ConstantOp::create(rewriter, loc, maxwidth_type, iattr);
  
  rewriter.replaceOpWithNewOp<mydialect::dialect_add>(addop, restype, v1, v);

  return success();
}

static LogicalResult SubAddConstantExpr(mydialect::dialect_add addop, PatternRewriter& rewriter) {

  // (a - c1) + c2 -> a + (c2 - c1)

  // CASE 1:
  // mydialect.sub a, c1
  // mydialect.add res, c2

  // arith.constant (c2 - c1)
  // mydialect.add a, c1pc2
  Location loc = addop.getLoc();

  Type restype = addop.getValueRes().getType();
  Value c2const = addop.getValueB();
  mydialect::dialect_sub op1_sub = addop.getValueA().getDefiningOp<mydialect::dialect_sub>();

  if (!op1_sub) {
    return failure();
  }

  Value v1 = op1_sub.getValueA();
  Value c1const = op1_sub.getValueB();

  IntegerAttr c1Attr;
  IntegerAttr c2Attr;
  if (!matchPattern(c1const, m_Constant(&c1Attr))) {
    return failure();
  }

  if (!matchPattern(c2const, m_Constant(&c2Attr))) {
    return failure();
  }

  APInt c1 = c1Attr.getValue();
  APInt c2 = c2Attr.getValue();
  unsigned max_width = std::max(c1.getBitWidth(), c2.getBitWidth());
  Type maxwidth_type;
  if (c1.getBitWidth() != max_width) {
    c1 = c1.sext(max_width);
    maxwidth_type = c2Attr.getType();
  }

  if (c2.getBitWidth() != max_width) {
    c2 = c2.sext(max_width);
    maxwidth_type = c1Attr.getType();
  }

  APInt cres = c2 - c1;
  
  IntegerAttr iattr = IntegerAttr::get(maxwidth_type, cres.getSExtValue());
  Value v = arith::ConstantOp::create(rewriter, loc, maxwidth_type, iattr);
  
  rewriter.replaceOpWithNewOp<mydialect::dialect_add>(addop, restype, v1, v);

  return success();
}

/** 
method for when an op has multiple canonicalization patterns to be matched (tablegen hasCanonicalizer = 1)
When we need to add multiple pattern matches to canonicalize, we use this method and add patterns to the rewrite set
*/
void mydialect::dialect_add::getCanonicalizationPatterns(RewritePatternSet& set, MLIRContext* context) {
  set.add(AddAddConstantExpr);
  set.add(SubAddConstantExpr);
}

static Type maxWidthType(Type a, Type b) {
  if (a.getIntOrFloatBitWidth() > b.getIntOrFloatBitWidth())
    return a;
  return b;
}


/** SUB op canonicalization + folding */

OpFoldResult mydialect::dialect_sub::fold(FoldAdaptor adaptor) {
  IntegerAttr a = dyn_cast_or_null<IntegerAttr>(adaptor.getValueA());
  
  IntegerAttr b = dyn_cast_or_null<IntegerAttr>(adaptor.getValueB());
  
  if (b) {
    if (b.getValue().isZero())
      return getValueA();
  }

  if (a && b) {
    unsigned max_width = std::max(a.getValue().getBitWidth(), b.getValue().getBitWidth());
    return IntegerAttr::get(getType(), a.getValue().sext(max_width) - b.getValue().sext(max_width));
  }
  return {};
}

/** 
method for when an op has a single canonicalization method hasCanonicalizeMethod = 1 
When there is no particular requirement to add multiple pattern matches to canonicalize, 
i.e. there is one canonicalization pattern per op.
*/
LogicalResult mydialect::dialect_sub::canonicalize(dialect_sub subop, mlir::PatternRewriter& rewriter) {
  
  /** 
    a + b; res - c -> a - c; res + b

    v1 + v2 , res - v3 -> v1 - v3, res + v2 
  */

  dialect_add addop = subop.getValueA().getDefiningOp<dialect_add>();
  if (!addop) {
    return failure();
  }

  Value v1 = addop.getValueA();
  Value v2 = addop.getValueB();
  
  // check if the result is only used in the next op otherwise do not reorder.
  if (!addop.getValueRes().hasOneUse())
    return failure();

  Value v3 = subop.getValueB();
  Type v1v3maxtype = maxWidthType(v1.getType(), v3.getType());
  Value res = rewriter.replaceOpWithNewOp<dialect_sub>(addop, v1v3maxtype, v1, v3);

  // Type v2vresmaxtype = maxWidthType(res.getType(), v2.getType());
  rewriter.replaceOpWithNewOp<dialect_add>(subop, res.getType(), res, v2);

  return success();
}

