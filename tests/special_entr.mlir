// RUN: reg_test_opt --mydialect-to-arith --mydialect-to-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @entr
func.func @entr(%a : tensor<10xf32>) -> tensor<10xf32> {
    // CHECK: tensor.empty
    // CHECK: linalg.generic
    // CHECK: arith.constant
    // CHECK-NEXT: arith.constant
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.select    
    // CHECK-NEXT: math.log
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: arith.negf
    // CHECK-NEXT: linalg.yield
    %res = mydialect.special_entr %a<tensor<10xf32>> : tensor<10xf32>
    return %res : tensor<10xf32>
}