voc_model_modules(voc_gsv_contracts
    common/src/core/core_api.ixx
    common/include/gsv/gsv_api.ixx
    common/include/gsv/cache.ixx)
target_link_libraries(voc_gsv_contracts PUBLIC voc_foundation)
voc_model_modules(voc_gsv_frontend_types
    common/src/frontend/data/data_api.ixx
    common/src/frontend/frontend_types_types.ixx
    common/src/frontend/utf8.ixx)

voc_model_modules(voc_gsv_zh_api common/src/frontend/zh/zh_api.ixx)
target_link_libraries(voc_gsv_zh_api PUBLIC voc_gsv_frontend_types voc_g2pw_modules)

voc_model_modules(voc_gsv_modules
    common/frontend_data/symbols.ixx
    common/src/frontend/bert_input.ixx
    common/src/frontend/en/en_api.ixx
    common/src/frontend/frontend_types.ixx
    common/src/frontend/frontend_cli.ixx
    common/src/frontend/ja/japanese.ixx
    common/src/frontend/ko/korean.ixx
    common/src/frontend/lang/lang_api.ixx
    common/src/frontend/yue/cantonese.ixx
    common/acoustic/chunk_plan.ixx
    common/t2s/plan.ixx
    common/src/model/model_api.ixx
    common/src/pipeline/pipeline_api.ixx
    v5dev/cfm_schedule.ixx
    v5turbo/cfm_schedule.ixx
    common/acoustic/acoustic.ixx
    common/acoustic/checkpoint.ixx
    common/reference_audio/reference_audio.ixx
    common/t2s/checkpoint.ixx
    common/t2s/t2s.ixx
    common/text_features/text_features.ixx
    common/src/model/model_api_types.ixx
    common/src/pipeline/pipeline_api_types.ixx)
target_link_libraries(voc_gsv_modules
    PUBLIC rvc_modules voc_audio_torch voc_gsv_zh_api voc_gsv_contracts voc_gsv_frontend_types)
target_link_libraries(voc_gsv_modules PUBLIC voc_neural_g2p_english)
