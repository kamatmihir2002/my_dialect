func.func @add_truncate(%a : i8, %b : i8) -> i32 {
    %res = mydialect.add %a <i8> , %b <i8> : {explicit} i32
    return %res : i32
}
