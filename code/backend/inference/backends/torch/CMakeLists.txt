include(script.cmake)
voc_add_torch_script(voc_torch)

if (voc_torch_gpu IN_LIST voc_gpu_targets)
    include(gpu.cmake)
endif ()
