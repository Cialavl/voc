add_library(voc_gsv_training_contracts STATIC)
target_sources(voc_gsv_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    synthesis/gsv/data.ixx synthesis/gsv/job.ixx)

add_library(voc_training_gpu_abi STATIC)
target_sources(voc_training_gpu_abi PUBLIC FILE_SET CXX_MODULES FILES
    conversion/rvc/gpu_abi/rvc_train_gpu_api.ixx
    synthesis/gsv/gpu_abi/dataset.ixx synthesis/gsv/gpu_abi/training.ixx)

add_library(voc_rvc_training_contracts STATIC)
target_sources(voc_rvc_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    conversion/rvc/common/model_contract.ixx conversion/rvc/rvc_api.ixx)

add_library(voc_rvc_training_internal STATIC
    conversion/rvc/common/trainer/replica_group.cpp
    conversion/rvc/common/trainer/tensorboard_events.cpp)
target_sources(voc_rvc_training_internal PUBLIC FILE_SET CXX_MODULES FILES
    conversion/rvc/common/training.ixx
    conversion/rvc/common/model_api.ixx
    conversion/rvc/common/train_api.ixx
    conversion/rvc/common/dataset/dataset.ixx
    conversion/rvc/common/features/features.ixx
    conversion/rvc/common/trainer/trainer.ixx
    conversion/rvc/common/trainer/networks.ixx
    conversion/rvc/common/trainer/checkpoint.ixx
    conversion/rvc/common/trainer/parallel.ixx
    conversion/rvc/common/trainer/tensorboard_events.ixx)
target_link_libraries(voc_rvc_training_internal PUBLIC voc_rvc_training_contracts rvc_modules
    PRIVATE voc_torch)

include(conversion/rvc/gpu.cmake)
if (VOC_BUILD_GSV_GPU)
    target_sources(voc_torch_gpu PRIVATE
        synthesis/gsv/gpu_abi/dataset.cpp
        synthesis/gsv/gpu_abi/training.cpp)
    target_link_libraries(voc_torch_gpu PRIVATE gsv_training_cuda voc_training_gpu_abi)
    target_link_options(voc_torch_gpu PRIVATE
        /EXPORT:gsv_prepare_dataset_gpu /EXPORT:gsv_train_api_version
        /EXPORT:gsv_train_available /EXPORT:gsv_train_run)
endif ()

if (VOC_GPU_BUILD_ONLY)
    return()
endif ()

voc_library(voc_training
    service/prepare_dataset.cpp
    service/training_job.cpp
    synthesis/gsv/gpu_client.cpp
    conversion/rvc/training_session.cpp
    service/rvc_train_runner.cpp)
target_link_libraries(voc_training PUBLIC voc_tasks gsv_engine voc_gsv_training_contracts voc_rvc_training_contracts
    voc_training_gpu_abi
    PRIVATE gsv_training voc_backends voc_audio voc_inference)
if(TARGET rvc_train)
    target_link_libraries(voc_training PUBLIC rvc_train)
endif()

target_sources(voc_training PUBLIC FILE_SET CXX_MODULES FILES
    service/service_api.ixx synthesis/gsv/gpu_client.ixx)

target_link_libraries(voc_training PRIVATE rvc_modules voc_gsv_contracts)
