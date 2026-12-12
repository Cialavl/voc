function(voc_add_rvc_training)
    set(RVC_TRAIN_DIR "${CMAKE_CURRENT_LIST_DIR}/common")
    voc_library(rvc_training_features "${RVC_TRAIN_DIR}/features/extract.cpp")
    target_sources(rvc_training_features PUBLIC FILE_SET CXX_MODULES FILES "${RVC_TRAIN_DIR}/features/extract.ixx")
    target_link_libraries(rvc_training_features
        PUBLIC voc_rvc_training_internal
        PRIVATE rvc_hubert rvc_rmvpe rvc_directml rvc_pitch rvc_model_support rvc_checkpoint_io
            voc_torch "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

    voc_library(rvc_train_dataset
        "${RVC_TRAIN_DIR}/dataset/dataset.cpp"
        "${RVC_TRAIN_DIR}/dataset/official_dataset.cpp"
        "${RVC_TRAIN_DIR}/features/features.cpp"
        "${RVC_TRAIN_DIR}/features/npy.cpp")
    target_link_libraries(rvc_train_dataset PUBLIC voc_rvc_training_internal
        PRIVATE rvc_training_features rvc_directml rvc_model_support voc_torch voc_wav
            "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")

    add_library(rvc_train STATIC
        "${RVC_TRAIN_DIR}/trainer/base_model.cpp"
        "${RVC_TRAIN_DIR}/trainer/discriminators.cpp"
        "${RVC_TRAIN_DIR}/trainer/netg_train.cpp"
        "${RVC_TRAIN_DIR}/trainer/posterior_encoder.cpp"
        "${RVC_TRAIN_DIR}/trainer/train_checkpoint.cpp"
        "${RVC_TRAIN_DIR}/trainer/trainer.cpp"
        "${RVC_TRAIN_DIR}/export/savee.cpp")
    voc_configure_msvc(rvc_train)
    target_sources(rvc_train PRIVATE FILE_SET CXX_MODULES
        BASE_DIRS "${RVC_TRAIN_DIR}" FILES
        "${RVC_TRAIN_DIR}/export/savee.ixx")
    foreach (target IN ITEMS rvc_training_features rvc_train_dataset rvc_train)
        if (RVC_WITH_CUDA)
            target_compile_definitions(${target} PRIVATE RVC_WITH_CUDA=1)
            target_include_directories(${target} PRIVATE "${CUDA_INCLUDE_DIR}")
        endif ()
    endforeach ()
    target_link_libraries(rvc_train PUBLIC voc_rvc_training_internal PRIVATE
        rvc_train_dataset rvc_model_support rvc_model_weights rvc_checkpoint_io rvc_netg_ops voc_torch)
    set_target_properties(rvc_train PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY "$<1:${VOC_ARTIFACT_DIR}/lib>")
endfunction()

voc_add_rvc_training()
