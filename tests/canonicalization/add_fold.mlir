// RUN: reg_test_opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @canon_add
func.func @canon_add(%a: i32) -> i32 {
    %ca = arith.constant 0 : i32
    %r1 = mydialect.add %a<i32>, %ca<i32> : i32
    return %r1 : i32
}

// CHECK-LABEL: func.func @canon_add2
func.func @canon_add2(%a: i32) -> i32 {
    %ca = arith.constant 10 : i32
    %cb = arith.constant 22 : i8
    %r1 = mydialect.add %ca<i32>, %cb<i8> : i32
    return %r1 : i32
}