add_library(voc_backend_api STATIC)
voc_configure_msvc(voc_backend_api)
target_sources(voc_backend_api PUBLIC FILE_SET CXX_MODULES BASE_DIRS .. FILES
    errors.ixx
    gpu_abi/inference_gpu.ixx
    ../inference/rvc/gpu_abi/gpu_abi_api.ixx
    ../inference/whisper/gpu_abi/gpu_abi_api.ixx)

voc_library(voc_gpu_runtime library.cpp)
target_sources(voc_gpu_runtime PUBLIC FILE_SET CXX_MODULES FILES library.ixx)
target_link_libraries(voc_gpu_runtime PUBLIC voc_backend_api voc_foundation)
