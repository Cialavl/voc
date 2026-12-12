add_library(voc_ct2_cuda_runtime STATIC model.cpp)
voc_configure_msvc(voc_ct2_cuda_runtime)
target_link_libraries(voc_ct2_cuda_runtime PUBLIC voc_ct2_api)
target_compile_definitions(voc_ct2_cuda_runtime PRIVATE VOC_CT2_LEGACY_MKL_COMPAT)
include("${CMAKE_CURRENT_LIST_DIR}/sdk_headers.cmake")
voc_ct2_sdk_headers(voc_ct2_cuda_runtime "${VOC_CT2_STATIC_ROOT}/include")
target_link_libraries(voc_ct2_cuda_runtime PRIVATE
    "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib"
    "${VOC_CT2_STATIC_ROOT}/lib/cpu_features.lib"
    "${ONEMPI_LIB_DIR}/libiomp5md.lib"
    "${OPENBLAS_ROOT}/lib/openblas.lib"
    CUDA::cudart_static CUDA::cublas CUDA::cublasLt
    "${CUDAToolkit_LIBRARY_DIR}/cudadevrt.lib"
    delayimp.lib)
target_link_options(voc_ct2_cuda_runtime INTERFACE
    /NODEFAULTLIB:LIBOMP
    /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll
    /IGNORE:4199 /STACK:16777216)
