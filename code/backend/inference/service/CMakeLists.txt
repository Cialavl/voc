# 推理服务组合根（含原 training/gpu.cmake 的 Torch GPU 训练适配对象）。
if (TARGET voc_torch_cuda)
    voc_add_gpu_engine(voc_torch_gpu)
    target_link_libraries(voc_torch_gpu PRIVATE voc_torch_cuda)

    # 训练 GPU 适配对象（RVC / GSV 训练插件本体）：插件 DLL 即训练 GPU 运行时。
    set(training_dir "${PROJECT_SOURCE_DIR}/backend/training/torch")
    add_library(voc_training_gpu_adapters OBJECT
        "${training_dir}/rvc/gpu_abi/training.cpp"
        "${training_dir}/gsv/gpu_abi/dataset.cpp"
        "${training_dir}/gsv/gpu_abi/training.cpp")
    voc_configure_msvc(voc_training_gpu_adapters)
    target_link_libraries(voc_training_gpu_adapters PRIVATE
        voc_rvc_training_session gsv_training voc_training_gpu_abi gsv_model_runtime voc_gsv_training_backend voc_rvc_training_backend)
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC_TRAINING=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_training_gpu_adapters)
    target_link_options(voc_torch_gpu PRIVATE
        /EXPORT:gsv_prepare_dataset_gpu /EXPORT:gsv_train_api_version
        /EXPORT:gsv_train_available /EXPORT:gsv_train_run /EXPORT:gsv_train_run_v2)
endif ()
add_subdirectory(inference)
add_subdirectory(training)
