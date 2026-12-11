add_mlir_dialect_library(MLIRmy_dialect
        my_dialect.cpp
        my_dialect_ops.cpp
        my_dialect_lowering.cpp
        my_dialect_canonicalization.cpp
        my_dialect_passes.cpp
        
        
        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/my_dialect

        DEPENDS
        MLIRmy_dialectIncGen
        MLIRmy_dialectPassesIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRInferTypeOpInterface
        MLIRArithDialect
        )