#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"

using namespace mlir;

#include "my_dialect/my_dialectDialect.cpp.inc"

void mydialect::mydialect::initialize() {
    addOperations<
        #define GET_OP_LIST
        #include "my_dialect/my_dialect.cpp.inc"
        >();
}