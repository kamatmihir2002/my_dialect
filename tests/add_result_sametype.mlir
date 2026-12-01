// add same type and result same type
func.func @add_truncate(%a : i32, %b : i32) -> i32 {
    %res = mydialect.add %a <i32> , %b <i32> : {explicit} i32
    return %res : i32
}
