// extend argument and add, result same width
func.func @add_truncate(%a : i8, %b : i16) -> i16 {
    %res = mydialect.add %a <i8> , %b <i16> : {explicit} i16
    return %res : i16
}
