add_library(voc_gsv_training_contracts STATIC)
voc_configure_msvc(voc_gsv_training_contracts)
target_sources(voc_gsv_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    torch/gsv/data.ixx torch/gsv/job.ixx)

add_library(voc_training_gpu_abi STATIC)
voc_configure_msvc(voc_training_gpu_abi)
target_sources(voc_training_gpu_abi PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/gpu_abi/rvc_train_gpu_api.ixx
    torch/gsv/gpu_abi/dataset.ixx torch/gsv/gpu_abi/training.ixx)

add_library(voc_rvc_training_contracts STATIC)
voc_configure_msvc(voc_rvc_training_contracts)
target_sources(voc_rvc_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/common/model_contract.ixx torch/rvc/rvc_api.ixx)
target_link_libraries(voc_rvc_training_contracts PUBLIC voc_training_diagnostics)

voc_library(voc_training_parallel common/replica_group.cpp)
target_sources(voc_training_parallel PUBLIC FILE_SET CXX_MODULES FILES common/parallel.ixx)
target_link_libraries(voc_training_parallel PRIVATE voc_torch)

voc_library(voc_training_diagnostics common/tensorboard_events.cpp)
target_sources(voc_training_diagnostics PUBLIC FILE_SET CXX_MODULES FILES
    common/mel_preview.ixx common/tensorboard_events.ixx)

add_library(voc_rvc_training_internal STATIC)
voc_configure_msvc(voc_rvc_training_internal)
target_sources(voc_rvc_training_internal PUBLIC FILE_SET CXX_MODULES FILES
    torch/rvc/common/training.ixx
    torch/rvc/common/model_api.ixx
    torch/rvc/common/train_api.ixx
    torch/rvc/common/dataset/dataset.ixx
    torch/rvc/common/features/features.ixx
    torch/rvc/common/trainer/trainer.ixx
    torch/rvc/common/trainer/networks.ixx
    torch/rvc/common/trainer/checkpoint.ixx)
target_link_libraries(voc_rvc_training_internal PUBLIC voc_rvc_training_contracts rvc_modules voc_training_parallel
    PRIVATE voc_torch)

include(torch/gsv/cmake/training.cmake)
if (NOT VOC_GPU_BUILD_ONLY)
    gsv_add_training("" FALSE)
endif ()
if (VOC_BUILD_RVC AND RVC_BUILD_TRAIN)
    include(torch/rvc/training.cmake)
    voc_library(voc_rvc_training_session torch/rvc/training_session.cpp)
    target_link_libraries(voc_rvc_training_session PUBLIC voc_rvc_training_contracts PRIVATE
        rvc_train rvc_index rvc_checkpoint_io rvc_model_support voc_audio voc_foundation voc_torch)
endif ()
if (VOC_BUILD_GSV_GPU)
    gsv_add_training("_cuda" TRUE)
endif ()
