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
    sovits/batch.cpp
    sovits/s2_checkpoint.cpp
    sovits/s2_finetune.cpp
    sovits/s2_poc.cpp
    export/s1_lightning_writer.cpp
    export/weights.cpp
    training_session.cpp)
target_sources(voc_compute_gsv PUBLIC FILE_SET training_backend TYPE CXX_MODULES FILES training_session.ixx)
target_link_libraries(voc_compute_gsv PUBLIC voc_gsv_training_api voc_gsv_training_contracts
    PRIVATE voc_compute_runtime voc_torch voc_training_policy gsv_model_features voc_gsv_modules
            rvc_checkpoint_io voc_audio rvc_modules)

# 组合根唯一的训练后端链接入口：带入 Torch 实现及其注册对象。
# /INCLUDE 防止只含静态初始化器的注册对象被静态库按需链接丢弃。
add_library(voc_gsv_training_backend INTERFACE)
target_link_libraries(voc_gsv_training_backend INTERFACE voc_compute_gsv voc_training_policy)
target_link_options(voc_gsv_training_backend INTERFACE
    "$<$<CXX_COMPILER_ID:MSVC>:/INCLUDE:gsv_torch_training_backend_register>")
