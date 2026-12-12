set(training_dir "${PROJECT_SOURCE_DIR}/backend/training/torch")
add_library(voc_training_gpu_adapters OBJECT
    "${training_dir}/rvc/gpu_abi/training.cpp"
    "${training_dir}/gsv/gpu_abi/dataset.cpp"
    "${training_dir}/gsv/gpu_abi/training.cpp")
voc_configure_msvc(voc_training_gpu_adapters)
target_link_libraries(voc_training_gpu_adapters PRIVATE
    voc_rvc_training_session gsv_training voc_training_gpu_abi gsv_model_runtime)
target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC_TRAINING=1)
target_link_libraries(voc_torch_gpu PRIVATE voc_training_gpu_adapters)
target_link_options(voc_torch_gpu PRIVATE
    /EXPORT:gsv_prepare_dataset_gpu /EXPORT:gsv_train_api_version
    /EXPORT:gsv_train_available /EXPORT:gsv_train_run)
