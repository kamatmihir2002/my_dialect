#ifndef MYDIALECT_C_DIALECT
#define MYDIALECT_C_DIALECT

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(mydialect, mydialect);

MLIR_CAPI_EXPORTED void mydialectRegisterAllDialects(MlirDialectRegistry registry);

#ifdef __cplusplus
}
#endif

#endif