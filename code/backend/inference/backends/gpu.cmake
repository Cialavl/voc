# 只检测开发工具包，运行时再由各后端探测设备。
find_package(CUDAToolkit 13.3 QUIET)
set(voc_gpu_targets "")
if (CUDAToolkit_FOUND)
    set(voc_gpu_targets voc_ggml_gpu voc_ct2_gpu voc_torch_gpu voc_onnxruntime_gpu)
    set(VOC_CT2_STATIC_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-static-openblas" CACHE PATH "CTranslate2 GPU 静态 SDK")
endif ()
