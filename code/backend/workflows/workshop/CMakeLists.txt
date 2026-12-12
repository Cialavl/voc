add_library(voc_workshop_emotion STATIC voice_export/emotion.cpp)
voc_configure_msvc(voc_workshop_emotion)
target_sources(voc_workshop_emotion PUBLIC FILE_SET CXX_MODULES FILES voice_export/emotion.ixx)

voc_library(voc_slice_project_storage project/slice_json.cpp)
target_sources(voc_slice_project_storage PUBLIC FILE_SET CXX_MODULES FILES project/slice_project.ixx)
target_link_libraries(voc_slice_project_storage PRIVATE voc_json voc_foundation)

voc_library(voc_workshop
    project/slice_project.cpp
    audio_batch.cpp
    data_job.cpp
    annotation/evaluate.cpp
    annotation/gold.cpp
    annotation/media.cpp
    slicing/align.cpp
    slicing/align_v5.cpp
    slicing/segmenter.cpp
    slicing/slice_analysis.cpp
    voice_export/factory.cpp
    voice_export/pipeline.cpp
    voice_export/quality.cpp)
target_link_libraries(voc_workshop PUBLIC voc_transcription voc_enhancement voc_gsv_training_contracts
    PRIVATE voc_assets voc_training voc_workshop_emotion voc_longcat_profile voc_audio_torch)
target_sources(voc_workshop PUBLIC FILE_SET public_api TYPE CXX_MODULES BASE_DIRS . FILES
    data_job.ixx annotation/annotation_api.ixx
    slicing/slicing_api.ixx voice_export/voice_export_api.ixx)
target_sources(voc_workshop PRIVATE FILE_SET CXX_MODULES BASE_DIRS . FILES
    workshop.ixx)

target_link_libraries(voc_workshop
    PUBLIC voc_audio voc_audio_batch_modules voc_audio_energy_api voc_tasks voc_slice_project_storage
    PRIVATE voc_gpu_runtime voc_frcrn_service voc_gsv_contracts voc_inference voc_wav voc_whisper_modules)
