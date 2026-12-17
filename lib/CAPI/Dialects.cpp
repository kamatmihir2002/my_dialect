#include "my_dialect-c/Dialects.h"
#include "my_dialect/my_dialect_dialect.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"

#include "mlir/InitAllDialects.h"

void mydialectRegisterAllDialects(MlirDialectRegistry registry) {
  mlir::DialectRegistry *reg = unwrap(registry);
  mlir::registerAllDialects(*reg);
}

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(mydialect, mydialect, mydialect::mydialect)
