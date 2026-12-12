voc_library(rvc_model_support
    src/core/audio.cpp src/core/audio_decode.cpp src/core/build_info.cpp)
voc_device_library(rvc_device
    SOURCES src/core/precision.cpp src/core/cuda_graph.cpp src/pipeline/offline.cpp
    LIBRARIES voc_torch rvc_modules
    DEFINITIONS RVC_WITH_CUDA=1)
rvc_apply_options(rvc_model_support)
target_compile_definitions(rvc_model_support PRIVATE RVC_VERSION_STRING="0.1.0")
target_link_libraries(rvc_model_support PUBLIC rvc_modules PRIVATE rvc_device voc_audio voc_audio_torch voc_torch)

voc_library(rvc_model_weights src/models/synthesizer_config.cpp src/models/weight_utils.cpp)
target_link_libraries(rvc_model_weights PUBLIC rvc_modules PRIVATE rvc_checkpoint_io voc_torch)

voc_library(rvc_netg_ops src/models/detail/netg/common.cpp src/models/detail/netg/flow.cpp)
target_link_libraries(rvc_netg_ops PUBLIC rvc_modules PRIVATE rvc_model_weights voc_torch)

voc_library(rvc_hubert
    ../../hubert/hubert_base/hubert.cpp
    ../../hubert/hubert_base/detail/hubert/config.cpp
    ../../hubert/hubert_base/detail/hubert/weights.cpp)
target_link_libraries(rvc_hubert PUBLIC rvc_modules PRIVATE
    voc_hubert_modules rvc_checkpoint_io rvc_model_weights voc_torch voc_json)

voc_library(rvc_rmvpe ../../rmvpe/rmvpe.cpp ../../rmvpe/detail/rmvpe/e2e_model.cpp)
target_link_libraries(rvc_rmvpe PUBLIC rvc_modules PRIVATE voc_rmvpe_modules voc_torch)

voc_library(rvc_pitch src/models/pm.cpp)
target_link_libraries(rvc_pitch PUBLIC rvc_modules PRIVATE voc_torch)

voc_library(rvc_directml "${rvc_graph_dir}/ort_dml.cpp" "${rvc_graph_dir}/dml_assets.cpp")
target_sources(rvc_directml PRIVATE
    "${ort_models}/detail/features.cpp"
    "${ort_models}/hubert/hubert.cpp"
    "${ort_models}/rmvpe/rmvpe.cpp"
    "${ort_models}/fcpe/fcpe.cpp")
target_sources(rvc_directml PRIVATE FILE_SET feature_api TYPE CXX_MODULES
    BASE_DIRS "${ort_models}" FILES "${ort_models}/detail/features.ixx")
target_link_libraries(rvc_directml PUBLIC rvc_modules PRIVATE
    rvc_model_weights voc_onnxruntime_cpu voc_gpu_runtime voc_torch voc_json)

voc_library(rvc_index
    src/index/detail/binary_reader.cpp src/index/detail/index_file.cpp
    src/index/detail/index_writer.cpp src/index/detail/l2_kernel.cpp
    src/index/index.cpp src/index/index_match.cpp src/index/index_naming.cpp)
target_sources(rvc_index PRIVATE FILE_SET CXX_MODULES BASE_DIRS src/index/detail FILES
    src/index/detail/binary_reader.ixx src/index/detail/index_file.ixx)
target_link_libraries(rvc_index PUBLIC rvc_modules PRIVATE rvc_model_support voc_torch)
