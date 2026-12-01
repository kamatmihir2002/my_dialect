#ifndef MY_DIALECT_PASSES
#define MY_DIALECT_PASSES

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mydialect {
    #define GEN_PASS_DECL
    #include "my_dialect/my_dialectPasses.h.inc"

    #define GEN_PASS_REGISTRATION
    #include "my_dialect/my_dialectPasses.h.inc"
}
#endif