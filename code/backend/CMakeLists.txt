function(voc_library name)
    add_library(${name} STATIC ${ARGN})
    target_include_directories(${name} PUBLIC "${PROJECT_SOURCE_DIR}")
    target_compile_definitions(${name} PUBLIC UNICODE _UNICODE)
endfunction()

if (VOC_ANY_GPU_MODULE OR VOC_BUILD_VOC_CT2 OR VOC_BUILD_ORT_GPU)
    add_custom_target(voc_gpu_engines)
endif ()

function(voc_add_gpu_engine target)
    add_library(${target} SHARED "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/inference/service/detail/gpu_abi/exports.cpp")
    target_link_libraries(${target} PRIVATE voc_backend_api)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}")
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${VOC_BIN_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}"
        CXX_SCAN_FOR_MODULES ON
        MSVC_RUNTIME_LIBRARY MultiThreaded)
    add_dependencies(voc_gpu_engines ${target})
endfunction()

add_subdirectory(foundation)
add_subdirectory(tasks)
add_subdirectory(audio)
add_subdirectory(workflows/assets/models)
add_subdirectory(inference/models)
add_subdirectory(inference/backends)
if (TARGET voc_torch_cuda)
    voc_add_gpu_engine(voc_torch_gpu)
    target_link_libraries(voc_torch_gpu PRIVATE voc_torch_cuda)
endif ()
add_subdirectory(inference/service)
add_subdirectory(training)

if (NOT VOC_GPU_BUILD_ONLY)
    add_subdirectory(workflows)
endif ()
