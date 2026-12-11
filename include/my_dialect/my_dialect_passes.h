#ifndef MY_DIALECT_PASSES
#define MY_DIALECT_PASSES

#include "mlir/Pass/Pass.h"
#include "mlir/IR/PatternMatch.h"

#include <memory>

void add_lowerings_arith(mlir::RewritePatternSet& set);
void add_lowerings_linalg(mlir::RewritePatternSet& set);

namespace mydialect {
    #define GEN_PASS_DECL
    #include "my_dialect/my_dialectPasses.h.inc"

    #define GEN_PASS_REGISTRATION
    #include "my_dialect/my_dialectPasses.h.inc"
}



#endif