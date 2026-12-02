// RUN: reg_test_opt --mydialect-to-arith-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @muldivadd
func.func @muldivadd(%a : i32, %b : i32, %opt : i32) -> i32 {
    // CHECK: arith.constant
    // CHECK-NEXT: arith.muli
    // CHECK-NEXT: arith.divsi
    // CHECK-NOT: arith.muldivadd
    %res = mydialect.muldivadd %a <i32> , %b <i32>, %opt <i32> by 32 : i32
    return %res : i32
}

// CHECK-LABEL: func.func @muldivadd_extend
func.func @muldivadd_extend(%a: i8, %b: i16, %opt: i16) -> i32 {
    // CHECK: arith.constant
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.muli
    // CHECK-NEXT: arith.divsi
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.addi

    // CHECK-NOT: arith.muldivadd
    %res = mydialect.muldivadd %a <i8> , %b <i16>, %opt <i16> by 48 : i32
    return %res : i32
}

//CHECK-LABEL: func.func @muldivadd_ext_trunc
func.func @muldivadd_ext_trunc(%a: i8, %b: i16, %opt: i8) -> i8 {
    // CHECK: arith.constant
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.muli
    // CHECK-NEXT: arith.divsi
    // CHECK-NEXT: arith.extsi
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: arith.trunci
    
    // CHECK-NOT: arith.muldivadd
    %res = mydialect.muldivadd %a <i8> , %b <i16>, %opt <i8> by 86  : i8
    return %res : i8
}


