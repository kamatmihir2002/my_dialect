// RUN: reg_test_opt --mydialect-to-arith %s | FileCheck %s

// CHECK-LABEL: func.func @muldivadd
func.func @muldivadd(%a : i32, %b : i32) -> i32 {
    %res = mydialect.muldivadd %a <i32> , %b <i32>  : i32
    // does (a * b / def_val) def_val is 10 by default
    return %res : i32
}


