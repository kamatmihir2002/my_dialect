func.func @add_truncate(%a : i32, %b : i16) -> i8 {
    %res = mydialect.add %a <i32> , %b <i16> : {explicit} i8
    return %res : i8
}

func.func @muldivadd(%a : i32, %b : i32) -> i32 {
    %res = mydialect.muldivadd %a <i32> , %b <i32>  : i8
    %res2 = mydialect.muldivadd %a <i32> , %b <i32> , %res <i8> : i32 
    %res3 = mydialect.muldivadd %a <i32> , %b <i32> by 32 : i8
    %res4 = mydialect.muldivadd %a <i32> , %b <i32>, %res3 <i8> by 64  : i8
    return %res2 : i32
}


