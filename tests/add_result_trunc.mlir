// RUN: reg_test_opt --mydialect-to-arith-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @add_truncate
func.func @add_truncate(%a : i32, %b : i32) -> i8 {
    // CHECK: arith.addi
    // CHECK-NEXT: arith.trunci
    // CHECK-NOT: mydialect.add

    %res = mydialect.add %a <i32> , %b <i32> : {explicit} i8
    return %res : i8
}
