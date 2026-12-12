set(GSV_TRAINING_DIR "${PROJECT_SOURCE_DIR}/backend/training/torch/gsv/common")
set(GSV_TRAINING_SOURCES
    "${GSV_TRAINING_DIR}/dataset/annotate.cpp"
    "${GSV_TRAINING_DIR}/dataset/bucket_sampler.cpp"
    "${GSV_TRAINING_DIR}/dataset/official_data.cpp"
    "${GSV_TRAINING_DIR}/dataset/s1_data.cpp"
    "${GSV_TRAINING_DIR}/dataset/s2_data.cpp"
    "${GSV_TRAINING_DIR}/dataset/slice_audio.cpp"
    "${GSV_TRAINING_DIR}/gpt/s1_adam_poc.cpp"
    "${GSV_TRAINING_DIR}/gpt/s1_architecture.cpp"
    "${GSV_TRAINING_DIR}/gpt/s1_finetune.cpp"
    "${GSV_TRAINING_DIR}/gpt/s1_lightning.cpp"
    "${GSV_TRAINING_DIR}/gpt/s1_poc.cpp"
    "${GSV_TRAINING_DIR}/gpt/scaled_adam.cpp"
    "${GSV_TRAINING_DIR}/sovits/s2_checkpoint.cpp"
    "${GSV_TRAINING_DIR}/sovits/s2_finetune.cpp"
    "${GSV_TRAINING_DIR}/sovits/s2_poc.cpp"
    "${GSV_TRAINING_DIR}/export/publication.cpp"
    "${GSV_TRAINING_DIR}/export/s1_lightning_writer.cpp"
    "${GSV_TRAINING_DIR}/export/weights.cpp"
    "${GSV_TRAINING_DIR}/runtime/amp.cpp")

function(gsv_add_training suffix with_cuda)
    set(training "gsv_training${suffix}")
    set(preparation "gsv_dataset_prep${suffix}")
    voc_library(${preparation} "${GSV_TRAINING_DIR}/dataset/prepare_dataset.cpp")
    target_sources(${preparation} PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${GSV_TRAINING_DIR}" FILES
        "${GSV_TRAINING_DIR}/dataset/dataset.ixx"
        "${GSV_TRAINING_DIR}/runtime/control.ixx")
    target_link_libraries(${preparation} PUBLIC voc_gsv_training_contracts
        PRIVATE gsv_model_features${suffix} voc_gsv_modules voc_audio)
    add_library(${training} STATIC "${GSV_TRAINING_DIR}/training.cpp" ${GSV_TRAINING_SOURCES})
    voc_configure_msvc(${training})
    target_sources(${training} PUBLIC FILE_SET training_api TYPE CXX_MODULES BASE_DIRS "${GSV_TRAINING_DIR}" FILES
        "${GSV_TRAINING_DIR}/training.ixx"
        "${GSV_TRAINING_DIR}/train_api.ixx"
        "${GSV_TRAINING_DIR}/gpt/gpt.ixx"
        "${GSV_TRAINING_DIR}/sovits/sovits.ixx"
        "${GSV_TRAINING_DIR}/export/publication.ixx")
    target_sources(${training} PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${GSV_TRAINING_DIR}" FILES
        "${GSV_TRAINING_DIR}/dataset/storage.ixx"
        "${GSV_TRAINING_DIR}/gpt/optimizer.ixx"
        "${GSV_TRAINING_DIR}/sovits/batch.ixx"
        "${GSV_TRAINING_DIR}/export/weights.ixx"
        "${GSV_TRAINING_DIR}/runtime/runtime.ixx"
        "${GSV_TRAINING_DIR}/train_api_types.ixx")
    target_link_libraries(${training}
        PUBLIC ${preparation} voc_gsv_training_contracts voc_gsv_contracts
        PRIVATE gsv_model_features${suffix} voc_gsv_modules rvc_checkpoint_io voc_audio
            voc_training_parallel voc_training_diagnostics rvc_modules
            "${CPP_LIBS_ROOT}/Boost/lib/libboost_json-vc145-mt-s-x64-1_91.lib")
    if (with_cuda)
        target_include_directories(${training} PRIVATE "${CUDA_INCLUDE_DIR}")
        target_include_directories(${preparation} PRIVATE "${CUDA_INCLUDE_DIR}")
    endif ()
endfunction()
