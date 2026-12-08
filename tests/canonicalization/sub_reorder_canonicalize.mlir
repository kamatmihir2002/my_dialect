// RUN: reg_test_opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: func.func @canon_add
func.func @canon_add(%a: i32) -> i32 {
    %c100 = arith.constant 100 : i32
    %c32 = arith.constant 32 : i16
    // CHECK: arith.constant 68
    %r1 = mydialect.add %a<i32>, %c100<i32> : i32
    %r2 = mydialect.sub %r1<i32>, %c32<i16> : i32
    return %r2 : i32
}

// CHECK-LABEL: func.func @canon_add2
func.func @canon_add2(%a: i32) -> (i32, i32) {
    %c100 = arith.constant 100 : i32
    %c32 = arith.constant 32 : i16
    // CHECK: mydialect.add
    // CHECK: mydialect.sub
    // COM: must remain the same, because the intermediate result is being used
    %r1 = mydialect.add %a<i32>, %c100<i32> : i32
    %r2 = mydialect.sub %r1<i32>, %c32<i16> : i32
    %rx = arith.addi %r1, %a : i32
    return %r2, %rx : i32, i32
}


// a + 100; res - 32 -> a - 32; res + 100