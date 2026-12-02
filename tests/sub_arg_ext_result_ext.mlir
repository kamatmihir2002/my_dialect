// RUN: reg_test_opt --mydialect-to-arith-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @add_truncate
func.func @add_truncate(%a : i8, %b : i16) -> i32 {
    // CHECK: arith.extsi
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.subi
    // CHECK-NOT: mydialect.sub
    %res = mydialect.sub %a <i8> , %b <i16> : {explicit} i32
    return %res : i32
}
