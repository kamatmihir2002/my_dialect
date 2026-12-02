#ifndef MYDIALECT_PASS
#define MYDIALECT_PASS

include "mlir/Pass/PassBase.td"

def lower_mydialect_pass : Pass<"mydialect-to-arith-linalg", "mlir::ModuleOp"> {
    let summary = "conversion of mydialect to arith and linalg ops";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::linalg::LinalgDialect",
        "mlir::math::MathDialect",
        "mlir::tensor::TensorDialect"
    ];

}
#endif
