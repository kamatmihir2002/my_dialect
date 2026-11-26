add_mlir_dialect_library(MLIRmydialect
        my_dialect.cpp
        my_dialect_ops.cpp
        
        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/my_dialect

        DEPENDS
        MLIRmydialectIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        )