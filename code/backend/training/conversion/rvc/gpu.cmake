if (VOC_BUILD_RVC_TRAIN_GPU AND RVC_WITH_CUDA AND TARGET rvc_train)
    target_sources(voc_torch_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/training_session.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/gpu_abi/training.cpp")
    target_compile_definitions(voc_torch_gpu PRIVATE VOC_GPU_HAS_RVC_TRAINING=1)
    target_link_libraries(voc_torch_gpu PRIVATE voc_audio rvc_train voc_training_gpu_abi voc_rvc_training_contracts
        "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
endif ()
