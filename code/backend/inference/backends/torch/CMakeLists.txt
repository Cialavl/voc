include(script.cmake)
voc_add_torch_script(voc_torch)

if (VOC_BUILD_TORCH_GPU)
    include(gpu.cmake)
endif ()
