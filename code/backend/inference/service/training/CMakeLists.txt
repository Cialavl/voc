voc_library(voc_training prepare_dataset.cpp training_job.cpp gsv_gpu_client.cpp rvc_train_runner.cpp)
target_sources(voc_training PUBLIC FILE_SET CXX_MODULES FILES service_api.ixx)
target_sources(voc_training PRIVATE FILE_SET internal TYPE CXX_MODULES FILES gsv_gpu_client.ixx)
target_link_libraries(voc_training
    PUBLIC voc_tasks voc_gsv_training_contracts voc_rvc_training_contracts
    PRIVATE gsv_dataset_prep gsv_training voc_gpu_runtime voc_training_gpu_abi voc_gsv_contracts voc_foundation)
if (TARGET voc_rvc_training_session)
    target_link_libraries(voc_training PRIVATE voc_rvc_training_session)
    target_compile_definitions(voc_training PRIVATE VOC_HAS_RVC_CPU_TRAINING)
endif ()
