func.func @add(%a : i8) -> i16 {
    %res = mydialect.add %a<i8>, %a<i8> : {explicit} i16
    return %res : i16
}