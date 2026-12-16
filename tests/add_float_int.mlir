
// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @add_fi
func.func @add_fi(%a : f32, %b : i16) -> f32 {

    %res = mydialect.add %a <f32> , %b <i16> :  f32
    return %res : f32
}

// CHECK-LABEL: func.func @add_iif
func.func @add_iif(%a : i32, %b : i32) -> f32 {

    %res = mydialect.add %a <i32> , %b <i32> :  f32
    return %res : f32
}
