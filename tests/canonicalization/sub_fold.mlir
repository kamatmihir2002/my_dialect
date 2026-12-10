// RUN: reg_test_opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @canon_sub
func.func @canon_sub(%a: i32) -> i32 {
    %ca = arith.constant 0 : i32
    // CHECK-NOT: mydialect.sub
    %r1 = mydialect.sub %a<i32>, %ca<i32> : i32
    return %r1 : i32
}

// CHECK-LABEL: func.func @canon_sub2
func.func @canon_sub2(%a: i32) -> i32 {
    %ca = arith.constant 10 : i32
    %cb = arith.constant 22 : i8
    // CHECK: arith.constant -12
    %r1 = mydialect.sub %ca<i32>, %cb<i8> : i32
    return %r1 : i32
}