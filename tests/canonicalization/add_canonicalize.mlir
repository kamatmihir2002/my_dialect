// RUN: reg_test_opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @canon_add
func.func @canon_add(%a: i32) -> i32 {
    %ca = arith.constant 100 : i32
    %cb = arith.constant 32 : i16
    // CHECK: arith.constant 132
    %r1 = mydialect.add %a<i32>, %ca<i32> : i32
    %r2 = mydialect.add %r1<i32>, %cb<i16> : i32
    return %r2 : i32
}
// CHECK-LABEL: func.func @canon_add2
func.func @canon_add2(%a: i32) -> i32 {
    %ca = arith.constant 100 : i32
    %cb = arith.constant 32 : i16
    // CHECK: arith.constant 132
    %r1 = mydialect.add %a<i32>, %ca<i32> : i32
    %r2 = mydialect.add %r1<i32>, %cb<i16> : i32
    %r3 = mydialect.add %r1<i32>, %r2<i32> : i32
    return %r3 : i32
}