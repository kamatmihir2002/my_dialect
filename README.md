# Sample MLIR Dialect Creation Repo

This is a sample template repo for creating custom mlir dialects. This dialect, `my_dialect` contains 4 sample operations, `add`,  `sub`, `muldivadd` and `logaddexp`.

1. `add` adds 2 args of signless integer type. may not be the same type.
2. `sub` subtracts second arg from first. Args of signless integer type, may not be the same type.
3. `muldivadd` performs `arg1 * arg2 / def_val` where the arguments are of signless integer type and the def_val is an optional integer attribute. Default value of `def_val` is 10. A third optional argument may also be provided, `opt`: if provided it is added into the final result.
4. `logaddexp` performs `log(e^x + e^y)` where x and y are input tensors of equal dimensions.

# Build

## Prerequisites

You must have the LLVM libraries and headers installed for thi to build.

## Building

To build, run:
```
cmake -S . -B build && cmake --build build
```

Create the build directory if cmake doesn't automatically create one for you. 

## Python Bindings

To build the python bindings, run:
```
cmake -S . -B build/ -DMLIR_ENABLE_BINDINGS_PYTHON=ON && cmake --build build --target mydialectPythonModules
```

## Testing

**NOTE:** Building python bindings and the `opt` tool before testing is mandatory, otherwise the python tests fail.

To test, run

```
cmake -S . -B build && cmake --build build --target check-mydialect
```

