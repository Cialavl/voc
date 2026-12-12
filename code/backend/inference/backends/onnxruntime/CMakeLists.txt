include(cpu.cmake)
if (voc_onnxruntime_gpu IN_LIST voc_gpu_targets)
    include(gpu.cmake)
endif ()
