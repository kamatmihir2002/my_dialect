// RUN: reg_test_opt --mydialect-to-arith --mydialect-to-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @entr
func.func @entr(%a : tensor<10xf32>) -> tensor<10xf32> {
    // CHECK: tensor.empty
    // CHECK: arith.constant
    // CHECK: arith.constant
    // CHECK: linalg.generic
    // CHECK: math.log
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: arith.negf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: linalg.yield
    %res = mydialect.special_entr %a<tensor<10xf32>> : tensor<10xf32>
    return %res : tensor<10xf32>
}

// CHECK-LABEL: func.func @entr2
func.func @entr2(%a : tensor<20xi8>) -> tensor<20xf32> {
    // CHECK: tensor.empty
    // CHECK: arith.constant
    // CHECK: arith.constant
    // CHECK: linalg.generic
    // CHECK: arith.sitofp
    // CHECK: math.log
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: arith.negf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: linalg.yield
    %res = mydialect.special_entr %a<tensor<20xi8>> : tensor<20xf32>
    return %res : tensor<20xf32>
}

// CHECK-LABEL: func.func @entr3
func.func @entr3(%a : tensor<20xi8>) -> tensor<20xf16> {
    // CHECK: tensor.empty
    // CHECK: arith.constant
    // CHECK: arith.constant
    // CHECK: linalg.generic
    // CHECK: arith.sitofp
     // CHECK: math.log
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: arith.negf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.truncf
    // CHECK-NEXT: linalg.yield
    %res = mydialect.special_entr %a<tensor<20xi8>> : tensor<20xf16>
    return %res : tensor<20xf16>
}

func.func @entr4(%a : tensor<20xf16>) -> tensor<20xf16> {
    // CHECK: tensor.empty
    // CHECK: arith.constant
    // CHECK: arith.constant
    // CHECK: linalg.generic
    // CHECK: arith.extf
    // CHECK: math.log
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: arith.negf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.cmpf
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.select
    // CHECK-NEXT: arith.truncf
    // CHECK-NEXT: linalg.yield
    %res = mydialect.special_entr %a<tensor<20xf16>> : tensor<20xf16>
    return %res : tensor<20xf16>
}