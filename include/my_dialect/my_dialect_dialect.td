
#ifndef MYDIALECT_DIALECT
#define MYDIALECT_DIALECT

include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

def mydialect : Dialect {
    let summary = "Custom Dialect";
    let name = "mydialect";
    let cppNamespace = "::mydialect";
    let hasConstantMaterializer = 1;
    let dependentDialects = ["::mlir::arith::ArithDialect"];
}

#endif
