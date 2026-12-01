func.func @add_truncate(%a : i32, %b : i32) -> i8 {
    %res = mydialect.add %a <i32> , %b <i32> : {explicit} i8
    return %res : i8
}

func.func @muldivaddp(%a : i32, %b : i32, %c : i8) -> i32 {
    %res = mydialect.muldivadd %a <i32> , %b <i32> , %c <i8> : i8
    %res2 = mydialect.muldivadd %a <i32> , %b <i32> , %c <i8>, %res <i8> : i32 
    return %res2 : i32
}


