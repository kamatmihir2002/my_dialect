// extend both args to result width and add
func.func @add_truncate(%a : i8, %b : i16) -> i32 {
    %res = mydialect.add %a <i8> , %b <i16> : {explicit} i32
    return %res : i32
}
