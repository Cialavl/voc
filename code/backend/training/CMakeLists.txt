voc_library(voc_training_gpu_abi)
target_sources(voc_training_gpu_abi PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/gpu_abi/rvc_train_gpu_api.ixx
    torch/gsv/gpu_abi/dataset.ixx torch/gsv/gpu_abi/training.ixx)

set(gsv_dir torch/gsv/common)
voc_library(voc_training_policy
    common/bucket_sampler.cpp common/schedule.cpp common/tensorboard_events.cpp
    torch/rvc/common/checkpoint.cpp torch/rvc/common/speakers.cpp
    ${gsv_dir}/dataset/epoch.cpp
    ${gsv_dir}/gpt/schedule.cpp
    ${gsv_dir}/export/checkpoint.cpp
    ${gsv_dir}/runtime/amp.cpp)
target_link_libraries(voc_training_policy PUBLIC voc_compute_api voc_gsv_training_contracts voc_rvc_training_contracts
    PRIVATE voc_rvc_paths)

voc_library(gsv_training
    ${gsv_dir}/training.cpp
    ${gsv_dir}/export/publication.cpp
    ${gsv_dir}/dataset/annotate.cpp
    ${gsv_dir}/dataset/bucket_sampler.cpp
    ${gsv_dir}/dataset/official_data.cpp
    ${gsv_dir}/dataset/s1_data.cpp
    ${gsv_dir}/dataset/s2_data.cpp
    ${gsv_dir}/dataset/s2_mel.cpp
    ${gsv_dir}/dataset/slice_audio.cpp)
target_sources(gsv_training PUBLIC FILE_SET CXX_MODULES FILES ${gsv_dir}/training.ixx)
target_link_libraries(gsv_training PUBLIC voc_gsv_training_contracts
    PRIVATE voc_compute_gsv voc_training_policy voc_annotation_data gsv_model_runtime voc_gsv_frontend_types)

voc_library(voc_rvc_training_session torch/rvc/training_session.cpp)
target_sources(voc_rvc_training_session PUBLIC FILE_SET CXX_MODULES FILES torch/rvc/rvc_api.ixx)
target_link_libraries(voc_rvc_training_session PUBLIC voc_rvc_training_contracts
    PRIVATE rvc_train voc_training_policy voc_audio voc_foundation)
