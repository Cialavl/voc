# 推理后端公共依赖/设备探测与插件组装 helper（原 dependencies.cmake 与 gpu.cmake 合并到此）。
set(LIBTORCH_ROOT "${CPP_LIBS_ROOT}/libtorch" CACHE PATH "LibTorch（/MT 静态）")
set(ONEMPI_LIB_DIR "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib" CACHE PATH "Intel OpenMP 目录")
set(OPENBLAS_ROOT "${CPP_LIBS_ROOT}/OpenBLAS-dynarch" CACHE PATH "OpenBLAS 根目录")

# 只检测开发工具包，运行时再由各后端探测设备。
# find_package(CUDAToolkit 13.3 QUIET) 在顶层 code/CMakeLists.txt 执行（CUDA::* 导入目标需全局可见）；此处读取 CUDAToolkit_FOUND。
# CACHE INTERNAL：让模型/服务/应用/测试子目录都看到同一份启用清单（原顶层 include 的全局语义）。
set(voc_gpu_targets "" CACHE INTERNAL "Enabled GPU plugin targets" FORCE)
if (CUDAToolkit_FOUND)
    set(voc_gpu_targets voc_ggml_gpu voc_ct2_gpu voc_torch_gpu voc_onnxruntime_gpu CACHE INTERNAL "Enabled GPU plugin targets" FORCE)
    set(VOC_CT2_STATIC_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas" CACHE PATH "CTranslate2 GPU 静态 SDK")
endif ()

# GPU plugin assembly helper shared by backend-owned plugin targets and the
# service composition roots. The exported ABI source lives with the service
# runtime contracts; plugin targets themselves are owned by their backends.
function(voc_add_gpu_engine target)
    add_library(${target} SHARED "${PROJECT_SOURCE_DIR}/backend/inference/service/runtime/gpu_abi/exports.cpp")
    voc_configure_msvc(${target})
    target_link_libraries(${target} PRIVATE voc_backend_api)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}")
    set_target_properties(${target} PROPERTIES
        FOLDER "GPU 插件"
        RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>"
        CXX_SCAN_FOR_MODULES ON)
endfunction()

set(VOC_LLAMA_ROOT "${CPP_LIBS_ROOT}/llamacpp-funasr-cpu-803b7fca" CACHE PATH "GGML 与 llama.cpp 静态 CPU SDK")
add_subdirectory(ggml)
add_subdirectory(llama_cpp)
add_subdirectory(ctranslate2)
add_subdirectory(torch)
add_subdirectory(onnxruntime)
