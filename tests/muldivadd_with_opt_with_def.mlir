
func.func @muldivadd(%a : i32, %b : i32, %opt : i32) -> i32 {
    %res = mydialect.muldivadd %a <i32> , %b <i32>, %opt <i32> by 64 : i32
    // does (a * b / def_val + opt) , default def_val is 10. 

    return %res : i32
}
