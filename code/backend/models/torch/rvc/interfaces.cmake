voc_model_modules(voc_rvc_index_contracts common/include/rvc/index/index_api.ixx)
voc_model_modules(voc_rvc_paths common/include/rvc/core/core_api.ixx)
target_sources(voc_rvc_paths PRIVATE "${CMAKE_CURRENT_LIST_DIR}/common/src/core/utf8_path.cpp")
voc_model_modules(rvc_modules
    common/rvc.ixx
    common/include/rvc/models/models_api.ixx
    ../../onnxruntime/rvc/dml_assets.ixx
    common/src/index/detail/l2_kernel.ixx
    common/src/pipeline/pitch.ixx
    v1/content_features.ixx
    v2/content_features.ixx
    common/include/rvc/core/core_api_types.ixx
    common/include/rvc/index/index_api_types.ixx
    common/include/rvc/io/io_api.ixx
    ../../onnxruntime/rvc/dml_api.ixx
    common/include/rvc/models/fcpe.ixx
    common/include/rvc/models/hubert.ixx
    common/include/rvc/models/rmvpe.ixx
    common/include/rvc/models/roformer.ixx
    common/include/rvc/models/separation_model.ixx
    common/include/rvc/models/synthesizer.ixx
    common/include/rvc/models/synthesizer_config.ixx
    common/include/rvc/models/vr_dsp.ixx
    common/include/rvc/models/vr_network.ixx
    common/include/rvc/models/weight_utils.ixx
    common/include/rvc/pipeline/pipeline_api.ixx
    common/src/io/detail/pickle_reader.ixx
    common/src/models/detail/detail_api.ixx
    common/src/models/detail/netg/netg_api.ixx
    ../../onnxruntime/torchgate/torchgate_graph.ixx)
target_link_libraries(rvc_modules PUBLIC voc_rvc_index_contracts voc_rvc_paths)
