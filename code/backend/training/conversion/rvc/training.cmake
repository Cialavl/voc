option(RVC_BUILD_TRAIN "构建 RVC C++ 训练链（rvc_train）" ON)
if (RVC_BUILD_TRAIN)
    set(RVC_TRAIN_DIR "${CMAKE_CURRENT_LIST_DIR}/common")
    add_library(rvc_train STATIC
        "${RVC_TRAIN_DIR}/dataset/dataset.cpp"
        "${RVC_TRAIN_DIR}/dataset/official_dataset.cpp"
        "${RVC_TRAIN_DIR}/features/extract.cpp"
        "${RVC_TRAIN_DIR}/features/features.cpp"
        "${RVC_TRAIN_DIR}/features/npy.cpp"
        "${RVC_TRAIN_DIR}/trainer/base_model.cpp"
        "${RVC_TRAIN_DIR}/trainer/discriminators.cpp"
        "${RVC_TRAIN_DIR}/trainer/netg_train.cpp"
        "${RVC_TRAIN_DIR}/trainer/posterior_encoder.cpp"
        "${RVC_TRAIN_DIR}/trainer/train_checkpoint.cpp"
        "${RVC_TRAIN_DIR}/trainer/trainer.cpp"
        "${RVC_TRAIN_DIR}/export/savee.cpp")
    target_sources(rvc_train PRIVATE FILE_SET CXX_MODULES
        BASE_DIRS "${RVC_TRAIN_DIR}" FILES
        "${RVC_TRAIN_DIR}/export/savee.ixx" "${RVC_TRAIN_DIR}/features/extract.ixx")
    rvc_apply_options(rvc_train)
    target_link_libraries(rvc_train PUBLIC rvc voc_torch voc_rvc_training_internal PRIVATE voc_wav)
    set_target_properties(rvc_train PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY                "${RVC_OUT_LIB}"
        ARCHIVE_OUTPUT_DIRECTORY_RELEASE        "${RVC_OUT_LIB}"
        ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${RVC_OUT_LIB}")
endif ()

if (TARGET rvc_train)
    target_link_libraries(rvc_train
        PUBLIC rvc_modules
        PRIVATE voc_wav)
endif ()
