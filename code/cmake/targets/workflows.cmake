voc_library(voc_settings lib/workflows/settings/config.cpp)
target_link_libraries(voc_settings PUBLIC voc_foundation)

voc_library(voc_audio_models
    lib/inference/models/frcrn/speech_frcrn_ans_cirm_16k/denoise.cpp
    lib/inference/models/uvr/hp2/uvr_hp2.cpp
    lib/inference/models/uvr/foxjoy/uvr_foxjoy.cpp)
target_include_directories(voc_audio_models PRIVATE
    lib/inference/models/rvc/common/src/models
    "${CPP_LIBS_ROOT}/onnxruntime/include")
target_link_libraries(voc_audio_models PRIVATE gsv_core gsv_checkpoint_io)

voc_library(voc_inference
    lib/inference/service/rvc/rvc_runner.cpp
    lib/inference/service/rvc/conversion_session.cpp
    lib/inference/service/rvc/realtime_host.cpp
    lib/inference/service/rvc/realtime_session.cpp
    lib/inference/service/enhancement/enhancement.cpp
    lib/inference/service/rvc/separation.cpp
    lib/inference/service/wav2vec2/ctc_align.cpp
    lib/inference/service/whisper/detail/ct2_gpu_client.cpp
    lib/inference/service/whisper/detail/whisper_gpu_client.cpp
    lib/inference/service/whisper/asr_cache.cpp
    lib/inference/service/whisper/whisper.cpp
    lib/inference/models/whisper/ctranslate2/whisper_model.cpp)
target_sources(voc_inference PUBLIC FILE_SET CXX_MODULES BASE_DIRS lib/inference/service
    FILES lib/inference/service/whisper/whisper.ixx
          lib/inference/service/rvc/separation.ixx
          lib/inference/service/longcat/longcat.ixx)
target_link_libraries(voc_inference PUBLIC voc_std)
target_link_libraries(voc_inference PUBLIC voc_torch_cpu voc_backends
    PRIVATE voc_ggml_cpu voc_funasr_cpu voc_sherpa_onnx_cpu voc_audio_models voc_torch)
if (TARGET voc_ct2_cpu)
    target_link_libraries(voc_inference PRIVATE voc_ct2_cpu)
    set_property(SOURCE lib/inference/service/whisper/whisper.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS VOC_HAS_CT2_CPU)
endif ()
if(TARGET rvc::engine)
    target_link_libraries(voc_inference PUBLIC rvc::engine)
endif()

voc_library(voc_training
    lib/training/service/training_job.cpp
    lib/training/conversion/rvc/training_session.cpp
    lib/training/service/rvc_train_runner.cpp)
target_link_libraries(voc_training PUBLIC voc_tasks gsv_engine
    PRIVATE gsv_training voc_backends voc_audio voc_inference)
if(TARGET rvc_train)
    target_link_libraries(voc_training PUBLIC rvc_train)
endif()

voc_library(voc_transcription lib/workflows/transcription/gsv_asr.cpp)
target_link_libraries(voc_transcription PUBLIC voc_inference)

voc_library(voc_assets
    lib/workflows/assets/history/assets.cpp
    lib/workflows/assets/models/model_catalog.cpp
    lib/workflows/assets/models/whisper_weights.cpp
    lib/workflows/assets/models/gsv_weight_catalog.cpp
    lib/workflows/assets/models/asr_model_assets.cpp
    lib/workflows/assets/models/gsv_model_fetch.cpp
    lib/workflows/assets/models/gsv_model_assets.cpp
    lib/workflows/assets/voices/voice_library.cpp)
target_link_libraries(voc_assets PUBLIC voc_settings voc_audio
    PRIVATE voc_inference voc_training voc_model_files)
target_link_libraries(voc_transcription PRIVATE voc_assets)

voc_library(voc_synthesis
    lib/workflows/synthesis/longcat/longcat.cpp
    lib/workflows/synthesis/gsv/gsv.cpp)
target_link_libraries(voc_synthesis PUBLIC voc_inference
    PRIVATE voc_assets voc_training)
target_sources(voc_synthesis PUBLIC FILE_SET CXX_MODULES BASE_DIRS lib/workflows/synthesis
    FILES lib/workflows/synthesis/longcat/synthesis.ixx)

voc_library(voc_conversion
    lib/workflows/conversion/file/rvc_conversion.cpp
    lib/workflows/conversion/realtime/realtime.cpp
    lib/workflows/conversion/rvc_training.cpp
    lib/workflows/conversion/speaker_manifest.cpp)
target_link_libraries(voc_conversion PUBLIC voc_inference voc_training
    PRIVATE voc_assets)

voc_library(voc_enhancement
    lib/workflows/enhancement/audio_batch.cpp
    lib/workflows/enhancement/separation_job.cpp)
target_link_libraries(voc_enhancement PUBLIC voc_inference voc_tasks)

voc_library(voc_workshop
    lib/workflows/workshop/project/slice_project.cpp
    lib/workflows/workshop/data_job.cpp
    lib/workflows/workshop/annotation/evaluate.cpp
    lib/workflows/workshop/annotation/gold.cpp
    lib/workflows/workshop/slicing/align.cpp
    lib/workflows/workshop/slicing/align_v5.cpp
    lib/workflows/workshop/slicing/energy.cpp
    lib/workflows/workshop/slicing/segmenter.cpp
    lib/workflows/workshop/slicing/slice_analysis.cpp
    lib/workflows/workshop/voice_export/emotion.cpp
    lib/workflows/workshop/voice_export/factory.cpp
    lib/workflows/workshop/voice_export/pipeline.cpp
    lib/workflows/workshop/voice_export/profile.cpp
    lib/workflows/workshop/voice_export/quality.cpp
    lib/workflows/workshop/voice_export/self_test.cpp
    lib/workflows/workshop/voice_export/voice_factory.cpp)
target_link_libraries(voc_workshop PUBLIC voc_transcription voc_tasks voc_enhancement
    PRIVATE voc_assets voc_training voc_torch libboost_json-vc145-mt-s-x64-1_91.lib)
target_compile_options(voc_workshop PRIVATE /wd4267 /wd4244 /wd4305 /wd4309)

voc_library(voc_application
    lib/workflows/application.cpp
    lib/workflows/support.cpp
    lib/workflows/test_hooks.cpp)
target_link_libraries(voc_application PUBLIC voc_settings voc_assets voc_workshop
    voc_synthesis voc_conversion)
