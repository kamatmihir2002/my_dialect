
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
// #include <iostream>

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
  
  Type maxwidth_type = c1Attr.getType();
  
  if (c1.getBitWidth() < max_width) {
    c1 = c1.sext(max_width);
    maxwidth_type = c2Attr.getType();
  }

  if (c2.getBitWidth() < max_width) {
    c2 = c2.sext(max_width);
  }

  APInt cres = c1 + c2;
  

  // std::cout<<"// {\n// const 1 extended width: "<<c1.getBitWidth()<<"\n";
  // std::cout<<"// const 2 extended width: "<<c2.getBitWidth()<<"\n";
  // std::cout<<"// const res extended width: "<<cres.getBitWidth()<<"\n";
  // std::cout<<"// result final width: "<<maxwidth_type.getIntOrFloatBitWidth()<<"\n";

  IntegerAttr iattr = IntegerAttr::get(maxwidth_type, cres.getSExtValue());
  // print iattr size conversion if there are any options.
  // std::cout<<"// iattr width: "<<iattr.getType().getIntOrFloatBitWidth()<<"\n// }\n\n";
  Value v = arith::ConstantOp::create(rewriter, loc, maxwidth_type, iattr);
  
  rewriter.replaceOpWithNewOp<dialect_add>(addop, restype, v1, v);

  return success();
}

/** SUB op canonicalization + folding */

OpFoldResult mydialect::dialect_sub::fold(FoldAdaptor adaptor) {
  /**
    folds mydialect.sub a, 0 to a 
    folds mydialect.sub c1, c2 to c1-c2
  */
  
  // why downcast?? 

  // cannot access getValue if not downcast

  IntegerAttr a = cast_if_present<IntegerAttr>(adaptor.getValueA());
  
  IntegerAttr b = cast_if_present<IntegerAttr>(adaptor.getValueB());
  
  if (b) {
    if (b.getValue().isZero())
      return getValueA();
  }

  // why not a??
  // because no negation op and we cannot create ops in fold

  
  /**
  constant a
  constant b
  sub a, b

  constant (a - b)
  */
  if (a && b) {
    unsigned result_width = getType().getIntOrFloatBitWidth();
    unsigned max_width = std::max(result_width, std::max(a.getValue().getBitWidth(), b.getValue().getBitWidth()));
    // make this semantically identical to mydialect sub conversion
    // trunc(ext(a, w) - ext(b, w), result_width)
    return IntegerAttr::get(getType(),
     (a.getValue().sext(max_width) - b.getValue().sext(max_width)).trunc(result_width)
    );
  }
  return {};
}