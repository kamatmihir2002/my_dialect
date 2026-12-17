#include "my_dialect-c/Passes.h"
#include "my_dialect/my_dialect_passes.h"

#include "mlir/InitAllPasses.h"
#include "mlir/Conversion/Passes.h"

void mydialectRegisterAllPasses(void) {
  // mlir::registerAllPasses();
  // ... etc.
  mydialect::registerlower_mydialect_pass_to_arith();
  mydialect::registerlower_mydialect_pass_to_linalg();

}
