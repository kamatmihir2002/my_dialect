#include "my_dialect/my_dialect_dialect.h"
#include "my_dialect/my_dialect_ops.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"

using namespace mlir;

#include "my_dialect/my_dialectDialect.cpp.inc"

void mydialect::mydialect::initialize() {
    addOperations<
        #define GET_OP_LIST
        #include "my_dialect/my_dialect.cpp.inc"
        >();
}

Operation* mydialect::mydialect::materializeConstant(OpBuilder& builder, Attribute value, Type type, Location loc) {
  if (arith::ConstantOp::isBuildableWith(value, type))
    return arith::ConstantOp::create(builder, loc, type, cast<TypedAttr>(value));
  return nullptr;
}