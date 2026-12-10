if (NOT VOC_ANY_GPU_MODULE AND NOT VOC_BUILD_VOC_CT2 AND NOT VOC_BUILD_ORT_GPU)
    return()
endif ()

add_custom_target(voc_gpu_engines)

function(voc_add_gpu_engine target)
    add_library(${target} SHARED lib/inference/service/detail/gpu_abi/exports.cpp)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(${target} PRIVATE ${VOC_COMPILE_OPTIONS})
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}"
        CXX_SCAN_FOR_MODULES OFF
        MSVC_RUNTIME_LIBRARY MultiThreaded)
    add_dependencies(voc_gpu_engines ${target})
endfunction()

include(lib/inference/backends/ggml/gpu.cmake)
include(lib/inference/backends/ctranslate2/gpu.cmake)
include(lib/inference/backends/torch/gpu.cmake)
include(lib/inference/backends/onnxruntime/gpu.cmake)
