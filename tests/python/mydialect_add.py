# RUN: env PYTHONPATH=%p/../../build/python_packages/mydialect python3.10 %s | FileCheck %s
import ctypes

from mlir_mydialect.ir import (
    Context,
    DialectRegistry,
    Module,
)
from mlir_mydialect.passmanager import PassManager
from mlir_mydialect.execution_engine import ExecutionEngine
from mlir_mydialect._mlir_libs._mlirRegisterEverything import (
    register_dialects
)
from mlir_mydialect.dialects import my_dialect_nanobind
from mlir_mydialect.runtime import (
    get_ranked_memref_descriptor,
    ranked_memref_to_numpy,
)

REGISTRY = DialectRegistry()
register_dialects(REGISTRY)

with Context():
    my_dialect_nanobind.register_dialects()
    my_dialect_nanobind.register_passes()

    module = Module.parse(r"""
        func.func @add_extend(%a : i8, %b : i16) -> i32 attributes { llvm.emit_c_interface } {
            %res = mydialect.add %a <i8> , %b <i16> :  i32
            return %res : i32
        }
        func.func @add_same(%a : i8, %b : i16) -> i16 attributes { llvm.emit_c_interface } {
            
            %res = mydialect.add %a <i8> , %b <i16> :  i16
            return %res : i16
        }
        func.func @add_truncate(%a : i16, %b : i32) -> i8 attributes { llvm.emit_c_interface } {
            %res = mydialect.add %a <i16> , %b <i32> :  i8
            return %res : i8
        }


    """)

    pipeline = (
                    "builtin.module("
                    "canonicalize,"
                    "mydialect-to-arith,"
                    "one-shot-bufferize{bufferize-function-boundaries},"
                    "convert-math-to-llvm,"
                    "convert-scf-to-cf,"
                    "convert-arith-to-llvm,"
                    "finalize-memref-to-llvm,"
                    "convert-func-to-llvm,"
                    "convert-cf-to-llvm,"
                    "reconcile-unrealized-casts"
                    ")"
    )

    

    PassManager.parse(pipeline).run(module.operation)   
    print(module) 
    engine = ExecutionEngine(module)

    a = 8
    b = 67
    
    aptr = ctypes.pointer(ctypes.c_int8(a))
    bptr = ctypes.pointer(ctypes.c_int16(b))
    resptr =  ctypes.pointer(ctypes.c_int32(0))
    engine.invoke("add_extend", aptr, bptr, resptr)
    result_np = resptr[0]

    dif = (a + b) - result_np

    # CHECK: PASS
    if (dif > 0):
        print("FAIL")
    else:
        print("PASS")

    aptr = (ctypes.c_int8 * 1)(a)
    bptr = (ctypes.c_int16 * 1)(b)
    resptr =  (ctypes.c_int16 * 1)(0)
    engine.invoke("add_same", aptr, bptr, resptr)
    result_np = resptr[0]

    dif = (a + b) - result_np

    # CHECK: PASS
    if (dif > 0):
        print("FAIL")
    else:
        print("PASS")

    # investigate these semantics
    aptr = (ctypes.c_int16 * 1)(a)
    bptr = (ctypes.c_int32 * 1)(b)
    resptr =  (ctypes.c_int8 * 1)(0)
    engine.invoke("add_truncate", aptr, bptr, resptr)
    result_np = resptr[0]

    dif = (a + b) - result_np

    # CHECK: PASS
    if (dif > 0):
        print("FAIL")
    else:
        print("PASS")