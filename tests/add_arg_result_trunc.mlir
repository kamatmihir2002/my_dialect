// extend arguments and add then truncate
func.func @add_truncate(%a : i16, %b : i32) -> i8 {
    %res = mydialect.add %a <i16> , %b <i32> : {explicit} i8
    return %res : i8
}
