// RUN: reg_test_opt --mydialect-to-arith-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @add_truncate
func.func @add_truncate(%a : i32, %b : i32) -> i32 {
    // CHECK: arith.subi
    // CHECK-NOT: mydialect.sub
    %res = mydialect.sub %a <i32> , %b <i32> : {explicit} i32
    return %res : i32
}
