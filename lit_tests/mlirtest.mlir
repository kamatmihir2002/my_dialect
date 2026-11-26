func.func @add(%a : i32) -> i32 {
    %res = mydialect.add %a, %a : i32
    return %res : i32
}

func.func @sub(%a : i32, %b : i32) -> i32 {
    %res = mydialect.sub %a, %a : i32
    return %res : i32
}