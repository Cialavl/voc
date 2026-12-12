# Only backend units and the model-level developer tests import these modules.
voc_library(voc_compute_rvc_internal)
target_sources(voc_compute_rvc_internal PUBLIC FILE_SET CXX_MODULES FILES
    training.ixx model_api.ixx train_api.ixx dataset/dataset.ixx features/features.ixx
    trainer/trainer.ixx trainer/networks.ixx trainer/checkpoint.ixx)
target_link_libraries(voc_compute_rvc_internal PUBLIC voc_rvc_training_contracts rvc_modules voc_compute_runtime
    PRIVATE voc_torch)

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
target_sources(rvc_train PRIVATE FILE_SET CXX_MODULES FILES features/extract.ixx export/savee.ixx)
target_link_libraries(rvc_train PUBLIC voc_rvc_training_contracts
    PRIVATE voc_compute_rvc_internal voc_torch voc_json voc_wav voc_rvc_manifest
        rvc_index rvc_model_support rvc_model_weights rvc_checkpoint_io rvc_netg_ops
        rvc_hubert rvc_rmvpe rvc_directml rvc_pitch)
set_target_properties(rvc_train PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "$<1:${VOC_ARTIFACT_DIR}/lib>")
