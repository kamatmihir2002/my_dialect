// RUN: reg_test_opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @canon_sub
func.func @canon_sub(%a: i32) -> i32 {
    %ca = arith.constant 0 : i32
    // CHECK-NOT: mydialect.sub
    %r1 = mydialect.sub %a<i32>, %ca<i32> : i32
    return %r1 : i32
}

// CHECK-LABEL: func.func @canon_sub2
func.func @canon_sub2() -> i8 {
    %ca = arith.constant 254 : i8
    %cb = arith.constant 1089 : i16
    // CHECK: arith.constant
    // CHECK-NOT: mydialect.sub
    %r1 = mydialect.sub %ca<i8>, %cb<i16> : i8
    return %r1 : i8
}