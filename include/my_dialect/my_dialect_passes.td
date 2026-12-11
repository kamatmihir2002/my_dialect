#ifndef MYDIALECT_PASS
#define MYDIALECT_PASS

include "mlir/Pass/PassBase.td"

def lower_mydialect_pass_to_arith : Pass<"mydialect-to-arith", "mlir::ModuleOp"> {
    let summary = "conversion of mydialect to arith ops";

    let dependentDialects = [
        "mlir::arith::ArithDialect"
    ];

}


def lower_mydialect_pass_to_linalg : Pass<"mydialect-to-linalg", "mlir::ModuleOp"> {
    let summary = "conversion of mydialect to linalg ops";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::linalg::LinalgDialect",
        "mlir::math::MathDialect",
        "mlir::tensor::TensorDialect"
    ];

}
#endif
