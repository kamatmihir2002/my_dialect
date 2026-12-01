// add same type and truncate result
func.func @add_truncate(%a : i32, %b : i32) -> i8 {
    %res = mydialect.add %a <i32> , %b <i32> : {explicit} i8
    return %res : i8
}
