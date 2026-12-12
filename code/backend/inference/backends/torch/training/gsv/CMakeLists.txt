voc_library(voc_compute_gsv
    dataset/audio.cpp
    dataset/prepare_dataset.cpp
    dataset/serialization.cpp
    dataset/s1_features.cpp
    dataset/s2_features.cpp
    gpt/s1_adam_poc.cpp
    gpt/s1_architecture.cpp
    gpt/s1_finetune.cpp
    gpt/s1_lightning.cpp
    gpt/s1_poc.cpp
    gpt/scaled_adam.cpp
    sovits/s2_checkpoint.cpp
    sovits/s2_finetune.cpp
    sovits/s2_poc.cpp
    export/s1_lightning_writer.cpp
    export/weights.cpp)
target_sources(voc_compute_gsv PRIVATE FILE_SET CXX_MODULES FILES
    dataset/storage.ixx gpt/optimizer.ixx sovits/batch.ixx
    export/weights.ixx runtime/runtime.ixx train_api_types.ixx)
target_link_libraries(voc_compute_gsv PUBLIC voc_gsv_training_contracts
    PRIVATE voc_compute_runtime voc_torch gsv_model_features voc_gsv_modules
            rvc_checkpoint_io voc_audio rvc_modules)
