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
    
    // get the largest width of all

    // get the result width

    // extend arg1 if less

    // extend arg2 if less

    // add
    
    // truncate to result if result less than max width
    
    return success();
  }
};

void add_lowerings(RewritePatternSet& set) {
    set.add<lower_add>(set.getContext());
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
    // target.addIllegalOp<mydialect::dialect_add>(); // uncomment when rewriter function is complete
    // ^^ can be adIllegalDialect as well if the entire dialect is guaranteed to be converted.

    RewritePatternSet set(context);
    add_lowerings(set);
    if (failed(applyPartialConversion(module, target, std::move(set))))
      signalPassFailure();
  }
};
