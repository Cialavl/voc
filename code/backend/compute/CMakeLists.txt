# Only project contracts are visible to the orchestration and service targets.
voc_library(voc_compute_api)
target_sources(voc_compute_api PUBLIC FILE_SET CXX_MODULES FILES
    runtime.ixx training.ixx mel_preview.ixx tensorboard_events.ixx)

voc_library(voc_gsv_training_contracts)
target_sources(voc_gsv_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    gsv/data.ixx gsv/job.ixx gsv/control.ixx gsv/dataset.ixx gsv/manifest.ixx
    gsv/audio.ixx gsv/gpt.ixx gsv/sovits.ixx gsv/publication.ixx gsv/train_api.ixx)
target_link_libraries(voc_gsv_training_contracts PUBLIC voc_compute_api voc_gsv_contracts)

voc_library(voc_rvc_training_contracts)
target_sources(voc_rvc_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    rvc/model_contract.ixx rvc/manifest.ixx rvc/session.ixx)
target_link_libraries(voc_rvc_training_contracts PUBLIC voc_compute_api voc_rvc_index_contracts)
