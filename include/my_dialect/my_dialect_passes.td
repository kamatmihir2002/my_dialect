#ifndef MYDIALECT_PASS
#define MYDIALECT_PASS

include "mlir/Pass/PassBase.td"

def lower_mydialect_pass : Pass<"mydialect-to-arith", "mlir::ModuleOp"> {
    let summary = "conversion of mydialect to arith ops";

    let dependentDialects = [
        "mlir::arith::ArithDialect"
    ];

}
#endif
