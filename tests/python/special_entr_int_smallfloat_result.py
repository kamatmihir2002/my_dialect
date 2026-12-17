# COM: Test for torch.special.entr variant where out argument is provided.
# input: int8 tensor
# output: float16 tensor

# RUN: env PYTHONPATH=%p/../../build/python_packages/mydialect python3.10 %s | FileCheck %s
import ctypes
import numpy as np
import torch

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

a = torch.randint(low = 0, high = 100, size = (100,), dtype = torch.int8)
a_out = torch.zeros((100,), dtype = torch.float16)
a_special_entr = torch.special.entr(a, out = a_out)

with Context():
    my_dialect_nanobind.register_dialects()
    my_dialect_nanobind.register_passes()

    module = Module.parse(r"""
    func.func @entr(%a : tensor<100xi8>) -> tensor<100xf16> attributes { llvm.emit_c_interface } {
        %res = mydialect.special_entr %a<tensor<100xi8>> : tensor<100xf16>
        return %res : tensor<100xf16>
    }
    """)

    pipeline = (
                    "builtin.module("
                    "canonicalize,"
                    "mydialect-to-arith,"
                    "mydialect-to-linalg,"

                    "one-shot-bufferize{bufferize-function-boundaries}," # tensors to buffer
                    "convert-linalg-to-loops,"                           # linalg to loops (scf)
                    "convert-scf-to-cf,"                                 # scf for to cf branch
                    "convert-cf-to-llvm,"                                # final llvm pass

                    "convert-math-to-llvm,"                    
                    "convert-arith-to-llvm,"
                    "finalize-memref-to-llvm,"
                    "convert-func-to-llvm,"
                    "reconcile-unrealized-casts"
                    ")"
    )
   
    PassManager.parse(pipeline).run(module.operation)    

    engine = ExecutionEngine(module)

    a_np = np.ascontiguousarray(a.numpy())
    ret_np = np.zeros((100,), dtype = np.float16)

    a_desc = get_ranked_memref_descriptor(a_np)
    ret_desc = get_ranked_memref_descriptor(ret_np)

    ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
    in0_arg = ctypes.pointer(ctypes.pointer(a_desc))

    engine.invoke("entr", ret_arg, in0_arg)
    result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
    actual = torch.from_numpy(result_np.copy())

    print(actual)
    print(a_out)

    dif = torch.sum(torch.pow((actual - a_out), 2.0))
    print(dif)
    # CHECK: PASS
    if (dif >= 1e-4):
        print("FAIL")
    else:
        print("PASS")