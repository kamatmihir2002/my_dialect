#ifndef MY_DIALECT_OP
#define MY_DIALECT_OP

include "my_dialect/my_dialect_dialect.td"

include "mlir/IR/OpBase.td"

class my_dialect_op<string mnemonic, list<Trait> traits = []> : Op<mydialect, mnemonic, traits>;

// "mydialect.add (%a, %b) {explicit} : (i32, i32) -> i16
def my_dialect_add : my_dialect_op<"add", [SameTypeOperands]> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` `:` attr-dict type($value_res)";
    let hasVerifier = 1;
}


def my_dialect_sub : my_dialect_op<"sub", [SameTypeOperands]> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` `:` attr-dict type($value_res)";
    let hasVerifier = 1;
}

def my_dialect_muldiv_add : my_dialect_op<"muldivadd", []> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b, AnyTypeOf<[I8, I16, I32]>:$value_def, Optional<AnyTypeOf<[I8, I16, I32]>>:$opt);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` `,` $value_def `<` type($value_def) `>` ( `,` $opt^ `<` type($opt) `>`)? `:` attr-dict type($value_res)";

}

#endif
