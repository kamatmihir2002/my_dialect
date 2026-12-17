// RUN: reg_test_opt --mydialect-to-arith --mydialect-to-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @lgaddexp
func.func @lgaddexp(%a : tensor<100xf32>, %b : tensor<100xf32>) -> tensor<100xf32> {
    // CHECK: linalg.elementwise
    // CHECK-SAME: <max_signed>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <sub>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <abs>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <negf>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <exp>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <log1p>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <add>
    %res = mydialect.logaddexp %a<tensor<100xf32>>, %b<tensor<100xf32>> : tensor<100xf32>
    return %res : tensor<100xf32>
}

// CHECK-LABEL: func.func @lgaddexp_broadcast
func.func @lgaddexp_broadcast(%a : tensor<5x1x100xf32>, %b : tensor<2x5x6x100xf32>) -> tensor<2x5x6x100xf32> {
    // CHECK: linalg.elementwise
    // CHECK-SAME: <max_signed>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <sub>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <abs>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <negf>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <exp>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <log1p>
    // CHECK: linalg.elementwise
    // CHECK-SAME: <add>
    %res = mydialect.logaddexp %a<tensor<5x1x100xf32>>, %b<tensor<2x5x6x100xf32>> : tensor<2x5x6x100xf32>
    return %res : tensor<2x5x6x100xf32>
}