#include "my_dialect-c/Dialects.h"
#include "my_dialect-c/Passes.h"

#include "mlir/Bindings/Python/IRCore.h"
#include "mlir/Bindings/Python/Nanobind.h"
namespace nb = nanobind;

NB_MODULE(_mydialectDialectsNanobind, m) {
  nb::module_ cusM = m.def_submodule("mydialect");

  cusM.def(
      "register_dialects",
      [](mlir::python::MLIR_BINDINGS_PYTHON_DOMAIN::DefaultingPyMlirContext
             context,
         bool load) {
        MlirContext ctx = context.get()->get();        // MlirDialectHandle handles[] = {
        // create registry
        MlirDialectRegistry extRegistry = mlirDialectRegistryCreate();
        
        // add our dialect
        MlirDialectHandle mydialect_handle = mlirGetDialectHandle__mydialect__();
        mlirDialectHandleInsertDialect(mydialect_handle, extRegistry);
        
        // register all dialects
        mydialectRegisterAllDialects(extRegistry);
        
        // attach registry to context
        mlirContextAppendDialectRegistry(ctx, extRegistry);
        
        // job done, delete registry
        mlirDialectRegistryDestroy(extRegistry);
      },
      nb::arg("context").none() = nb::none(), nb::arg("load") = true);

  cusM.def("register_passes",
    []() {
      // register all passes (our + upstream)
      mydialectRegisterAllPasses();
    });
}
