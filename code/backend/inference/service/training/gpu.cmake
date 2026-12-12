set(training_dir "${PROJECT_SOURCE_DIR}/backend/training/torch")
if (VOC_BUILD_RVC_TRAIN_GPU AND RVC_WITH_CUDA AND TARGET rvc_train)
    target_sources(voc_torch_gpu PRIVATE
        "${training_dir}/rvc/gpu_abi/training.cpp")
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC_TRAINING=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_rvc_training_session voc_training_gpu_abi)
endif ()

if (VOC_BUILD_GSV_GPU)
    target_sources(voc_torch_gpu PRIVATE
        "${training_dir}/gsv/gpu_abi/dataset.cpp"
        "${training_dir}/gsv/gpu_abi/training.cpp")
    target_link_libraries(voc_torch_gpu PRIVATE gsv_training_cuda voc_training_gpu_abi)
    target_link_options(voc_torch_gpu PRIVATE
        /EXPORT:gsv_prepare_dataset_gpu /EXPORT:gsv_train_api_version
        /EXPORT:gsv_train_available /EXPORT:gsv_train_run)
endif ()
