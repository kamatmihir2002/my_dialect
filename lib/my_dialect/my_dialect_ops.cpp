#include "my_dialect/my_dialect_ops.h"
#include "my_dialect/my_dialect_dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"



using namespace mlir;

#define GET_OP_CLASSES
#include "my_dialect/my_dialect.cpp.inc"

LogicalResult mydialect::dialect_add::verify() {
    Type var_a = getValueA().getType();
    Type var_b = getValueB().getType();
    Type var_res = getValueRes().getType();
    
    if (var_a != var_b) {
        return emitOpError() << "Currently supports operands being same.\n";
    }

    unsigned int wa = 0, wb = 0, wres = 0;
    if (auto intType = dyn_cast<IntegerType>(var_a)) {
        wa = intType.getWidth();
    }
    if (auto intType = dyn_cast<IntegerType>(var_b)) {
        wb = intType.getWidth();
    }
    if (auto intType = dyn_cast<IntegerType>(var_res)) {
        wres = intType.getWidth();
    }

    
    if (wa != wres && !(*this)->hasAttr("explicit")) {
        mlir::emitWarning(getLoc()) << "Bit width mismatch between operand and result, might result in information loss. Consider making conversion explicit.\n";
    }
    return success();
}


LogicalResult mydialect::dialect_sub::verify() {
    Type var_a = getValueA().getType();
    Type var_b = getValueB().getType();
    Type var_res = getValueRes().getType();
    
    if (var_a != var_b) {
        return emitOpError() << "Currently supports operands being same.\n";
    }

    unsigned int wa = 0, wb = 0, wres = 0;
    if (auto intType = dyn_cast<IntegerType>(var_a)) {
        wa = intType.getWidth();
    }
    if (auto intType = dyn_cast<IntegerType>(var_b)) {
        wb = intType.getWidth();
    }
    if (auto intType = dyn_cast<IntegerType>(var_res)) {
        wres = intType.getWidth();
    }

    if (wa != wres && !(*this)->hasAttr("explicit")) {
        mlir::emitWarning(getLoc()) << "Bit width mismatch between operand and result, might result in information loss. Consider making conversion explicit.\n";
    }
    return success();
}