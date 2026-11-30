func.func @add_truncate(%a : i32, %b : i32) -> i8 {
    %res = mydialect.add %a , %b <i32> : {explicit} i8
    return %res : i8
}

func.func @add_extend(%a : i8, %b : i8) -> i32 {
    %res = mydialect.add %a , %b <i8> : {explicit} i32
    return %res : i32
}


func.func @add(%a : i8, %b : i8) -> i8 {
    %res = mydialect.add %a , %b <i8> : {explicit} i8
    return %res : i8
}