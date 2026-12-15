voc_library(voc_training_gpu_abi)
target_sources(voc_training_gpu_abi PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/gpu_abi/rvc_train_gpu_api.ixx
    torch/gsv/gpu_abi/dataset.ixx torch/gsv/gpu_abi/training.ixx)

set(gsv_dir torch/gsv/common)
# GSV training business/backend interfaces: active finetune options, data-prep
# prefetching and the annotation callback model. Pure compute contracts stay in
# voc_gsv_training_contracts; these interfaces belong to the training layer.
voc_library(voc_gsv_training_api ${gsv_dir}/backend.cpp)
target_sources(voc_gsv_training_api PUBLIC FILE_SET CXX_MODULES FILES
    ${gsv_dir}/train_api.ixx
    ${gsv_dir}/backend.ixx
    ${gsv_dir}/dataset/batch_prefetch.ixx
    ${gsv_dir}/dataset/annotation.ixx
    ${gsv_dir}/gpt/gpt.ixx
    ${gsv_dir}/sovits/sovits.ixx)
target_link_libraries(voc_gsv_training_api PUBLIC voc_gsv_training_contracts)

voc_library(voc_training_policy
    common/bucket_sampler.cpp common/schedule.cpp common/tensorboard_events.cpp
    torch/rvc/checkpoint_plan.cpp
    torch/rvc/common/checkpoint.cpp torch/rvc/common/speakers.cpp
    ${gsv_dir}/dataset/epoch.cpp
    ${gsv_dir}/gpt/schedule.cpp
    ${gsv_dir}/job.cpp
    ${gsv_dir}/export/checkpoint.cpp
    ${gsv_dir}/export/checkpoint_policy.cpp
    ${gsv_dir}/runtime/amp.cpp)
target_sources(voc_training_policy PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/checkpoint_plan.ixx)
target_link_libraries(voc_training_policy PUBLIC voc_compute_api voc_gsv_training_api voc_gsv_training_contracts voc_rvc_training_contracts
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
target_link_libraries(gsv_training PUBLIC voc_gsv_training_api voc_gsv_training_contracts
    PRIVATE voc_training_policy voc_annotation_data voc_foundation voc_gsv_frontend_types)

set(rvc_dir torch/rvc)
# RVC training project-owned backend port + pure DTO/rule contracts (no Torch/SDK).
# rvc.train (voc_rvc_training_contracts) stays re-exported through this module so
# import voc.training.conversion.rvc remains source compatible.
voc_library(voc_rvc_training_api ${rvc_dir}/backend.cpp)
target_sources(voc_rvc_training_api PUBLIC FILE_SET CXX_MODULES FILES ${rvc_dir}/backend.ixx)
target_link_libraries(voc_rvc_training_api PUBLIC voc_rvc_training_contracts PRIVATE voc_foundation)

# Business facade: public DTO re-exports + run_rvc_training dispatch through the
# installed backend port. Concrete Torch/RVC compute is linked only by the
# composition root (voc_rvc_training_backend in models/torch/rvc/training).
voc_library(voc_rvc_training_session ${rvc_dir}/training_session.cpp)
target_sources(voc_rvc_training_session PUBLIC FILE_SET CXX_MODULES FILES ${rvc_dir}/rvc_api.ixx)
target_link_libraries(voc_rvc_training_session PUBLIC voc_rvc_training_api)
