if (VOC_BUILD_ORT_GPU)
    add_library(voc_ort_dml_sdk INTERFACE)
    target_link_libraries(voc_ort_dml_sdk INTERFACE
        "${CPP_LIBS_ROOT}/onnxruntime/lib/onnxruntime-directml.lib"
        DirectML dxguid d3d12 dxgi dxcore)
endif ()
