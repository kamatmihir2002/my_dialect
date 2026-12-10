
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

LogicalResult mydialect::dialect_add::canonicalize(dialect_add addop, PatternRewriter& rewriter) {

  // (a + c1) + c2 -> a + (c1 + c2)

  // CASE:
  // res = mydialect.add a, c1
  // res2 = mydialect.add res, c2

  // c1pc2 = arith.constant (c1+c2)
  // res2 = mydialect.add a, c1pc2
  Location loc = addop.getLoc();

  Type restype = addop.getValueRes().getType();
  Value c1const = addop.getValueB();
  dialect_add op1_add = addop.getValueA().getDefiningOp<dialect_add>();
  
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
  
  rewriter.replaceOpWithNewOp<dialect_add>(addop, restype, v1, v);

  return success();
}

/** SUB op canonicalization + folding */

OpFoldResult mydialect::dialect_sub::fold(FoldAdaptor adaptor) {
  /**
    folds mydialect.sub a, 0 to a  
  */
  
  // we use dyn_cast_if_present to narrow the type returned by adaptor.getValueA()
  /**
    adaptor.getValueA() only returns attributes. If value is not an attribute, it returns null.
    Here however narrowing of type from Attribute to IntegerAttr is still required.
    We dont want this to crash if input is null or if getValueA is not a constant attrib,
     so we use dynamic casts.
  */
  IntegerAttr a = dyn_cast_if_present<IntegerAttr>(adaptor.getValueA());
  
  IntegerAttr b = dyn_cast_if_present<IntegerAttr>(adaptor.getValueB());
  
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