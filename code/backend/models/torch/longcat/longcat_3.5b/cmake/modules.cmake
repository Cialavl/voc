if (TARGET tvlib_modules)
    return()
endif ()
add_library(tvlib_modules STATIC)
voc_configure_msvc(tvlib_modules)
target_sources(tvlib_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}/.." FILES
    "${CMAKE_CURRENT_LIST_DIR}/../tvlib.ixx")
target_compile_features(tvlib_modules PUBLIC cxx_std_23)
target_compile_options(tvlib_modules INTERFACE "$<INSTALL_INTERFACE:/utf-8>")
