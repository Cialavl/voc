set(GSV_TRAINING_DIR "${PROJECT_SOURCE_DIR}/backend/training/synthesis/gsv/common")
file(GLOB GSV_TRAINING_SOURCES CONFIGURE_DEPENDS
    "${GSV_TRAINING_DIR}/dataset/*.cpp"
    "${GSV_TRAINING_DIR}/gpt/*.cpp"
    "${GSV_TRAINING_DIR}/sovits/*.cpp"
    "${GSV_TRAINING_DIR}/export/*.cpp"
    "${GSV_TRAINING_DIR}/runtime/*.cpp")

function(gsv_add_training suffix with_cuda)
    set(training "gsv_training${suffix}")
    add_library(${training} STATIC "${GSV_TRAINING_DIR}/training.cpp" ${GSV_TRAINING_SOURCES})
    target_sources(${training} PUBLIC FILE_SET training_api TYPE CXX_MODULES BASE_DIRS "${GSV_TRAINING_DIR}" FILES
        "${GSV_TRAINING_DIR}/training.ixx"
        "${GSV_TRAINING_DIR}/train_api.ixx"
        "${GSV_TRAINING_DIR}/dataset/dataset.ixx"
        "${GSV_TRAINING_DIR}/gpt/gpt.ixx"
        "${GSV_TRAINING_DIR}/sovits/sovits.ixx"
        "${GSV_TRAINING_DIR}/export/publication.ixx"
        "${GSV_TRAINING_DIR}/runtime/control.ixx")
    target_sources(${training} PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${GSV_TRAINING_DIR}" FILES
        "${GSV_TRAINING_DIR}/dataset/annotate_window.ixx"
        "${GSV_TRAINING_DIR}/dataset/storage.ixx"
        "${GSV_TRAINING_DIR}/gpt/optimizer.ixx"
        "${GSV_TRAINING_DIR}/sovits/batch.ixx"
        "${GSV_TRAINING_DIR}/export/weights.ixx"
        "${GSV_TRAINING_DIR}/runtime/runtime.ixx"
        "${GSV_TRAINING_DIR}/train_api_types.ixx")
    target_include_directories(${training} PRIVATE
        "${GSV_TRAINING_DIR}"
        "${GSV_CHECKPOINT_IO}/src/models"
        "${CPP_LIBS_ROOT}/onnxruntime/include")
    target_link_libraries(${training}
        PUBLIC gsv_core${suffix} voc_gsv_training_contracts
        PRIVATE gsv_checkpoint_io${suffix} voc_audio voc_rvc_training_internal
            "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
    target_link_libraries(${training}
        PUBLIC voc_gsv_contracts voc_gsv_modules
        PRIVATE rvc_modules voc_audio)
    if (with_cuda)
        target_include_directories(${training} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()
