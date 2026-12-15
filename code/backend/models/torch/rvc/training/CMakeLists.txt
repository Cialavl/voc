# Only backend units and the model-level developer tests import these modules.
voc_library(voc_compute_rvc_internal)
target_sources(voc_compute_rvc_internal PUBLIC FILE_SET CXX_MODULES FILES
    training.ixx model_api.ixx train_api.ixx dataset/dataset.ixx features/features.ixx
    trainer/trainer.ixx trainer/networks.ixx trainer/checkpoint.ixx)
target_link_libraries(voc_compute_rvc_internal PUBLIC voc_rvc_training_contracts rvc_modules voc_compute_runtime
    PRIVATE voc_torch)

# 清单编解码器是序列化适配器：源码放在 models/torch/rvc/common/src/io/，避免 training/ 目录
# 直接包含 Boost.JSON（R19）；目标名与链接方保持不变，训练业务只通过 compute/rvc/manifest.ixx
# 导出的模块 voc.data.rvc_manifest 使用清单。
voc_library(voc_rvc_manifest "${PROJECT_SOURCE_DIR}/backend/models/torch/rvc/common/src/io/training_manifest.cpp")
target_link_libraries(voc_rvc_manifest PUBLIC voc_rvc_training_contracts PRIVATE voc_rvc_paths voc_json)

voc_library(rvc_train
    session.cpp
    dataset/dataset.cpp
    dataset/official_dataset.cpp
    features/extract.cpp
    features/features.cpp
    features/npy.cpp
    trainer/base_model.cpp
    trainer/discriminators.cpp
    trainer/netg_train.cpp
    trainer/posterior_encoder.cpp
    trainer/train_checkpoint.cpp
    trainer/trainer.cpp
    export/savee.cpp)
target_sources(rvc_train PRIVATE FILE_SET CXX_MODULES FILES export/savee.ixx)
target_link_libraries(rvc_train PUBLIC voc_rvc_training_contracts
    PRIVATE voc_compute_rvc_internal voc_torch voc_json voc_wav voc_rvc_manifest voc_foundation voc_training_policy
        # R06：G/D 成对检查点选择的纯规则在 voc.training.rvc.checkpoint_plan（voc_training_policy），
        # trainer.cpp 需要编译期模块 BMI，因此这里直接 PRIVATE 链接；策略层只依赖契约层，无循环。
        rvc_index rvc_model_support rvc_model_weights rvc_checkpoint_io rvc_netg_ops
        rvc_hubert rvc_rmvpe rvc_directml rvc_pitch)
set_target_properties(rvc_train PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "$<1:${VOC_ARTIFACT_DIR}/lib>")

# ---------------------------------------------------------------------------
# RVC training slice C: backend-owned Torch training session (RvcTrainingSession,
# module rvc.training.torch_session) plus the composition-root interface target.
# voc_compute_rvc_training owns only the execution orchestration unit and its
# static registrar; Torch/RVC compute and pure policy are carried by
# voc_rvc_training_backend so every composition root links one entry:
#   * code/backend/inference/service/training/CMakeLists.txt: voc_training PRIVATE
#   * code/backend/inference/service/training/gpu.cmake: voc_training_gpu_adapters
# /INCLUDE keeps rvc_torch_training_backend_register (the registrar in
# training_session.cpp) from being discarded when the static archive is linked.
# ---------------------------------------------------------------------------
voc_library(voc_compute_rvc_training training_session.cpp)
target_sources(voc_compute_rvc_training PUBLIC FILE_SET CXX_MODULES FILES training_session.ixx)
target_link_libraries(voc_compute_rvc_training PUBLIC voc_rvc_training_api
    PRIVATE voc_training_policy voc_audio voc_foundation)

# 组合根唯一的 RVC 训练后端链接入口：带入 Torch 实现及其注册对象。
add_library(voc_rvc_training_backend INTERFACE)
target_link_libraries(voc_rvc_training_backend INTERFACE
    voc_compute_rvc_training rvc_train voc_training_policy)
target_link_options(voc_rvc_training_backend INTERFACE
    "$<$<CXX_COMPILER_ID:MSVC>:/INCLUDE:rvc_torch_training_backend_register>")
