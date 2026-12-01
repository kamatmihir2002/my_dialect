# Sample MLIR Dialect Creation Repo

This is a sample template repo for creating custom mlir dialects. This dialect, `my_dialect` contains 2 sample operations, `add` and  `sub`.

# Build

## Prerequisites

You must have the LLVM libraries and headers installed for thi to build.

## Building

To build, run:
```
cmake -S . -B build && cmake --build build
```

Create the build directory if cmake doesn't automatically create one for you. 

## Testing

To test, run

```
cmake -S . -B build && cmake --build build --target test
```

