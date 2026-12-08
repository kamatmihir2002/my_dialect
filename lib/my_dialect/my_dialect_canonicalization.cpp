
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

Lowerings defined here:

*/
/**
FOLDING
*/


OpFoldResult mydialect::dialect_add::fold(FoldAdaptor adaptor) {
  auto a = dyn_cast_or_null<IntegerAttr>(adaptor.getValueA());
  
  auto b = dyn_cast_or_null<IntegerAttr>(adaptor.getValueB());
  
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


OpFoldResult mydialect::dialect_sub::fold(FoldAdaptor adaptor) {
  auto a = dyn_cast_or_null<IntegerAttr>(adaptor.getValueA());
  
  auto b = dyn_cast_or_null<IntegerAttr>(adaptor.getValueB());
  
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
CANONICALIZATION
*/

static LogicalResult AddAddConstantExpr(mydialect::dialect_add addop, PatternRewriter& rewriter) {

  // (a + c1) + c2 -> a + (c1 + c2)

  // CASE 1:
  // mydialect.add a, c1
  // mydialect.add res, c2

  // arith.constant (c1+c2)
  // mydialect.add a, c1pc2
  Location loc = addop.getLoc();

  Type restype = addop.getValueRes().getType();
  auto c1const = addop.getValueB();
  auto op1_add = addop.getValueA().getDefiningOp<mydialect::dialect_add>();
  
  if (!op1_add) {
    return failure();
  }

  if (!op1_add.getValueRes().hasOneUse())
    return failure();

  auto v1 = op1_add.getValueA();
  auto c2const = op1_add.getValueB();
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
  
  auto iattr = IntegerAttr::get(maxwidth_type, cres.getSExtValue());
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
  auto c2const = addop.getValueB();
  auto op1_sub = addop.getValueA().getDefiningOp<mydialect::dialect_sub>();

  if (!op1_sub) {
    return failure();
  }

  if (!op1_sub.getValueRes().hasOneUse())
    return failure();

  auto v1 = op1_sub.getValueA();
  auto c1const = op1_sub.getValueB();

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
  
  auto iattr = IntegerAttr::get(maxwidth_type, cres.getSExtValue());
  Value v = arith::ConstantOp::create(rewriter, loc, maxwidth_type, iattr);
  
  rewriter.replaceOpWithNewOp<mydialect::dialect_add>(addop, restype, v1, v);

  return success();
}

static Type maxWidthType(Type a, Type b) {
  if (a.getIntOrFloatBitWidth() > b.getIntOrFloatBitWidth())
    return a;
  return b;
}

static LogicalResult ReorderAddSubToSubAdd(mydialect::dialect_sub subop, PatternRewriter& rewriter) {
  
  /** 
    a + b; res - c -> a - c; res + b

    v1 + v2 , res - v3 -> v1 - v3, res + v2 
  */

  auto addop = subop.getValueA().getDefiningOp<mydialect::dialect_add>();
  if (!addop) {
    return failure();
  }


  auto v1 = addop.getValueA();
  auto v2 = addop.getValueB();
  
  // check if the result is only used in the next op otherwise do not reorder.
  if (!addop.getValueRes().hasOneUse())
    return failure();

  Value v3 = subop.getValueB();
  Type v1v3maxtype = maxWidthType(v1.getType(), v3.getType());
  Value res = rewriter.replaceOpWithNewOp<mydialect::dialect_sub>(addop, v1v3maxtype, v1, v3);

  // Type v2vresmaxtype = maxWidthType(res.getType(), v2.getType());
  rewriter.replaceOpWithNewOp<mydialect::dialect_add>(subop, res.getType(), res, v2);

  return success();
}


void mydialect::dialect_add::getCanonicalizationPatterns(RewritePatternSet& set, MLIRContext* context) {
  set.add(AddAddConstantExpr);
  set.add(SubAddConstantExpr);
}


void mydialect::dialect_sub::getCanonicalizationPatterns(RewritePatternSet& set, MLIRContext* context) {
  set.add(ReorderAddSubToSubAdd);
}
