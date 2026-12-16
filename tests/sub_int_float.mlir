
// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @sub_if
func.func @sub_if(%a : f32, %b : i16) -> i32 {
    // CHECK: arith.sitofp
    // CHECK: arith.subf
    // CHECK: arith.fptosi
    %res = mydialect.sub %a <f32> , %b <i16> :  i32
    return %res : i32
}

// CHECK-LABEL: func.func @sub_ffi
func.func @sub_ffi(%a : f32, %b : f16) -> i32 {
    // CHECK: arith.extf
    // CHECK: arith.subf
    // CHECK: arith.fptosi
    %res = mydialect.sub %a <f32> , %b <f16> :  i32
    return %res : i32
}
