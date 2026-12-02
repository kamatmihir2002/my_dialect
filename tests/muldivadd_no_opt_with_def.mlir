// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @muldivadd
func.func @muldivadd(%a : i32, %b : i32) -> i32 {
    %res = mydialect.muldivadd %a <i32> , %b <i32> by 32  : i32
    // does (a * b / def_val) , assigns def_val using by. No opt_val yet
    return %res : i32
}

