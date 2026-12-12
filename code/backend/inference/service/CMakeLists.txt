function(voc_add_gpu_engine target)
    add_library(${target} SHARED "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/runtime/gpu_abi/exports.cpp")
    voc_configure_msvc(${target})
    target_link_libraries(${target} PRIVATE voc_backend_api)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}")
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<1:${VOC_BIN_DIR}>"
        CXX_SCAN_FOR_MODULES ON)
endfunction()

if (TARGET voc_torch_cuda)
    voc_add_gpu_engine(voc_torch_gpu)
    target_link_libraries(voc_torch_gpu PRIVATE voc_torch_cuda)
    include(training/gpu.cmake)
endif ()
add_subdirectory(inference)

add_subdirectory(training)
