# ONNX Runtime 后端：CPU/DirectML SDK、静/动态引擎与宿主适配（原 cpu.cmake、gpu.cmake 合并到此）。
add_library(voc_onnxruntime_api STATIC)
voc_configure_msvc(voc_onnxruntime_api)
target_sources(voc_onnxruntime_api PUBLIC FILE_SET CXX_MODULES FILES onnxruntime_api.ixx)
add_library(voc_ort_headers INTERFACE)
target_include_directories(voc_ort_headers SYSTEM INTERFACE "${CPP_LIBS_ROOT}/onnxruntime/include")
add_library(voc_ort_cpu_sdk INTERFACE)
target_link_libraries(voc_ort_cpu_sdk INTERFACE "${CPP_LIBS_ROOT}/onnxruntime/lib/onnxruntime.lib")
# CPU variant: statically links onnxruntime.lib and resolves its CPU bindings inside the backend.
voc_library(voc_onnxruntime_engine ort_runtime.cpp)
target_sources(voc_onnxruntime_engine PUBLIC FILE_SET CXX_MODULES FILES native.ixx)
target_link_libraries(voc_onnxruntime_engine PUBLIC voc_onnxruntime_api
    PRIVATE voc_ort_headers voc_ort_cpu_sdk)

if (voc_onnxruntime_gpu IN_LIST voc_gpu_targets)
    add_library(voc_ort_dml_sdk INTERFACE)
    target_link_libraries(voc_ort_dml_sdk INTERFACE
        "${CPP_LIBS_ROOT}/onnxruntime/lib/onnxruntime-directml.lib"
        DirectML dxguid d3d12 dxgi dxcore)
    # DirectML variant: only this engine references the DirectML provider export.
    voc_library(voc_onnxruntime_engine_dml ort_runtime.cpp)
    target_sources(voc_onnxruntime_engine_dml PUBLIC FILE_SET CXX_MODULES FILES native.ixx)
    target_compile_definitions(voc_onnxruntime_engine_dml PRIVATE VOC_ORT_HAS_DML=1)
    target_link_libraries(voc_onnxruntime_engine_dml PUBLIC voc_onnxruntime_api
        PRIVATE voc_ort_headers voc_ort_dml_sdk)
endif ()

# Host-facing adapter assembly (C ABI service wrappers + project module
# voc.inference.backends.onnxruntime) belongs to the ONNX Runtime backend, not
# the orchestration service. Models/services may link this backend target.
voc_library(voc_onnxruntime_cpu session.cpp service.cpp)
target_link_libraries(voc_onnxruntime_cpu PUBLIC voc_onnxruntime_api
    PRIVATE voc_onnxruntime_engine voc_gpu_runtime)

if (TARGET voc_ort_dml_sdk)
    voc_add_gpu_engine(voc_onnxruntime_gpu)
    target_sources(voc_onnxruntime_gpu PRIVATE service.cpp)
    target_compile_definitions(voc_onnxruntime_gpu PRIVATE VOC_GPU_HAS_ONNXRUNTIME=1)
    target_link_libraries(voc_onnxruntime_gpu PRIVATE voc_onnxruntime_engine_dml)
endif ()
