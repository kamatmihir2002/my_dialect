#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"


using namespace mlir;

#define GET_OP_CLASSES
#include "my_dialect/my_dialect.cpp.inc"

