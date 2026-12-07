# Sample MLIR Dialect Creation Repo

This is a sample template repo for creating custom mlir dialects. This dialect, `my_dialect` contains 4 sample operations, `add`,  `sub`, `muldivadd` and `logaddexp`.

1. `add` adds 2 args of signless integer type. may not be the same type.
2. `sub` subtracts second arg from first. Args of signless integer type, may not be the same type.
3. `muldivadd` performs `arg1 * arg2 / def_val` where the arguments are of signless integer type and the def_val is an optional integer attribute. Default value of `def_val` is 10. A third optional argument may also be provided, `opt`: if provided it is added into the final result.
4. `logaddexp` performs `log(e^x + e^y)` where x and y are input tensors of equal dimensions.

# Build

## Virtual Environment

It is MUST that a virtual environment be initialized in the following way to install the required packages:

```
python3.10 -m venv .venv/private
source .venv/private/bin/activate
python3.10 -m pip install --upgrade pip
pip install -r requirements.txt

```
## Prerequisites

You must have the LLVM libraries and headers installed for this to build. Additionally nanobind must be available, which should be covered if a virtual environment has been created and the requirements are installed.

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

