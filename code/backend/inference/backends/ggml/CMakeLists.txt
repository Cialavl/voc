# GGML 计算图、设备注册与接口模块（原 graph.cmake 合并到此）。
find_package(ggml CONFIG REQUIRED PATHS "${VOC_LLAMA_ROOT}/lib/cmake/ggml" NO_DEFAULT_PATH)
if (GGML_CUDA OR GGML_SHARED_LIB)
    message(FATAL_ERROR "VOC_LLAMA_ROOT requires a static CPU GGML SDK")
endif ()

voc_library(voc_ggml_execution)
target_sources(voc_ggml_execution PUBLIC FILE_SET CXX_MODULES FILES execution.ixx)
add_library(voc_ggml_graph STATIC cpu_graph.cpp execution.cpp)
target_link_libraries(voc_ggml_graph PUBLIC voc_ggml_execution)
voc_configure_msvc(voc_ggml_graph)
target_sources(voc_ggml_graph PUBLIC FILE_SET CXX_MODULES FILES cpu_graph.ixx)
target_include_directories(voc_ggml_graph SYSTEM PRIVATE "${VOC_LLAMA_ROOT}/include")
# Link exactly one registry at the final DLL, never both CPU and CPU+CUDA.
add_library(voc_ggml_cpu_runtime INTERFACE)
target_link_libraries(voc_ggml_cpu_runtime INTERFACE ggml::ggml)

add_library(voc_ggml_device_modules STATIC)
voc_configure_msvc(voc_ggml_device_modules)
target_sources(voc_ggml_device_modules PUBLIC FILE_SET CXX_MODULES FILES cuda_device.ixx)
if (voc_ggml_gpu IN_LIST voc_gpu_targets)
    add_library(voc_ggml_cuda_device STATIC cuda_device.cpp)
    voc_configure_msvc(voc_ggml_cuda_device)
    target_link_libraries(voc_ggml_cuda_device PUBLIC voc_ggml_device_modules
        PRIVATE CUDA::cudart_static)
endif ()
