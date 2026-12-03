// RUN: reg_test_opt --mydialect-to-arith --mydialect-to-linalg --linalg-generalize-named-ops --linalg-fuse-elementwise-ops %s | FileCheck %s

// CHECK-LABEL: func.func @lgaddexp
func.func @lgaddexp(%a : tensor<?xf32>, %b : tensor<?xf32>) -> tensor<?xf32> {
    %res = mydialect.logaddexp %a , %b out %b : tensor<?xf32>
    return %res : tensor<?xf32>
}