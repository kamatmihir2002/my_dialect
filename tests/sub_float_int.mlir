
// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @sub_fi
func.func @sub_fi(%a : f32, %b : i16) -> f32 {

    %res = mydialect.sub %a <f32> , %b <i16> :  f32
    return %res : f32
}

// CHECK-LABEL: func.func @sub_iif
func.func @sub_iif(%a : i32, %b : i32) -> f32 {

    %res = mydialect.sub %a <i32> , %b <i32> :  f32
    return %res : f32
}
