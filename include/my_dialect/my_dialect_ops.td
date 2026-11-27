#ifndef MY_DIALECT_OP
#define MY_DIALECT_OP

include "my_dialect/my_dialect_dialect.td"

include "mlir/IR/OpBase.td"

class my_dialect_op<string mnemonic, list<Trait> traits = []> : Op<mydialect, mnemonic, traits>;

def my_dialect_add : my_dialect_op<"add"> {
    let arguments = (ins I32:$value_a, I32:$value_b);
    let results = (outs I32:$value_res);
    let assemblyFormat = "$value_a `,` $value_b attr-dict `:` type($value_a)";
}


def my_dialect_sub : my_dialect_op<"sub"> {
    let arguments = (ins I32:$value_a, I32:$value_b);
    let results = (outs I32:$value_res);
    let assemblyFormat = "$value_a `,` $value_b attr-dict `:` type($value_a)";
}


#endif
