
// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @add_if
func.func @add_if(%a : f32, %b : i16) -> i32 {

    %res = mydialect.add %a <f32> , %b <i16> :  i32
    return %res : i32
}

// CHECK-LABEL: func.func @add_ffi
func.func @add_ffi(%a : f32, %b : f16) -> i32 {

    %res = mydialect.add %a <f32> , %b <f16> :  i32
    return %res : i32
}
