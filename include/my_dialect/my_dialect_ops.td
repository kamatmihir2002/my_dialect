#ifndef MY_DIALECT_OP
#define MY_DIALECT_OP

include "my_dialect/my_dialect_dialect.td"

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class my_dialect_op<string mnemonic, list<Trait> traits = []> : Op<mydialect, mnemonic, traits>;

// "mydialect.add (%a, %b) {explicit} : (i32, i32) -> i16
def my_dialect_add : my_dialect_op<"add", [Commutative, Pure]> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` `:` attr-dict type($value_res)";
    // let hasVerifier = 1;
    let hasCanonicalizeMethod = 1;
    // let hasFolder = 1;
}


def my_dialect_sub : my_dialect_op<"sub", [Pure]> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` `:` attr-dict type($value_res)";
    // let hasVerifier = 1;
    // let hasCanonicalizeMethod = 1;
    let hasFolder = 1;
}

def my_dialect_muldiv_add : my_dialect_op<"muldivadd", []> {
    let arguments = (ins AnyTypeOf<[I8, I16, I32]>:$value_a, AnyTypeOf<[I8, I16, I32]>:$value_b, Optional<AnyTypeOf<[I8, I16, I32]>>:$opt, DefaultValuedAttr<I32Attr, "10">:$def_val);
    let results = (outs AnyTypeOf<[I8, I16, I32]>:$value_res);
    let assemblyFormat = "$value_a `<` type($value_a) `>` `,` $value_b `<` type($value_b) `>` ( `,` $opt^ `<` type($opt) `>`)? ( `by` $def_val^ )? `:` attr-dict type($value_res)";
}

def my_dialect_logaddexp : my_dialect_op<"logaddexp", [SameOperandsAndResultType]> {
    let arguments = (ins AnyTensor:$value_a, AnyTensor:$value_b, AnyTensor:$value_out);
    let results = (outs AnyTensor:$value_res);
    let assemblyFormat = "$value_a `,` $value_b `out` $value_out `:` attr-dict type($value_res)";
}

#endif
