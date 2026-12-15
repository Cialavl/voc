# Only project contracts are visible to the orchestration and service targets.
voc_library(voc_compute_api)
target_sources(voc_compute_api PUBLIC FILE_SET CXX_MODULES FILES
    runtime.ixx training.ixx mel_preview.ixx tensorboard_events.ixx)

voc_library(voc_gsv_training_contracts)
target_sources(voc_gsv_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    gsv/data.ixx gsv/job.ixx gsv/control.ixx gsv/dataset.ixx gsv/manifest.ixx
    gsv/audio.ixx gsv/publication.ixx)
target_link_libraries(voc_gsv_training_contracts PUBLIC voc_compute_api voc_gsv_contracts)

# 合成工作流/服务门面/模型实现共享的纯项目请求与事件契约（无 SDK/Torch 依赖）。
voc_library(voc_gsv_synthesis_contracts)
target_sources(voc_gsv_synthesis_contracts PUBLIC FILE_SET CXX_MODULES FILES
    gsv/synthesis.ixx gsv/synthesis_service.ixx)

# ASR 资产文件名契约：资产准备与推理模型共用的纯命名模块。
voc_library(voc_asr_asset_contracts)
target_sources(voc_asr_asset_contracts PUBLIC FILE_SET CXX_MODULES FILES
    asr/assets.ixx)

voc_library(voc_rvc_training_contracts rvc/amp_state.cpp)
target_sources(voc_rvc_training_contracts PUBLIC FILE_SET CXX_MODULES FILES
    rvc/model_contract.ixx rvc/manifest.ixx rvc/session.ixx rvc/amp_state.ixx)
target_link_libraries(voc_rvc_training_contracts PUBLIC voc_compute_api voc_rvc_index_contracts)

# RVC 服务纯合同（请求/结果/规则/模型工具 DTO，无 Torch/实现）。位于 compute 层，
# 工作流只链接这些纯合同；会话/模型工具实现由组合根注入。
voc_library(voc_rvc_runtime_api)
target_sources(voc_rvc_runtime_api PUBLIC FILE_SET CXX_MODULES BASE_DIRS rvc/contracts FILES
    rvc/contracts/rvc_backend.ixx
    rvc/contracts/rvc_model_tools_backend.ixx)
target_link_libraries(voc_rvc_runtime_api PUBLIC voc_rvc_runtime_contracts)

voc_library(voc_rvc_service_modules)
target_sources(voc_rvc_service_modules PUBLIC FILE_SET CXX_MODULES BASE_DIRS rvc/contracts FILES
    rvc/contracts/service_api.ixx
    rvc/contracts/service_cache.ixx
    rvc/contracts/service_rules.ixx)
target_link_libraries(voc_rvc_service_modules PUBLIC voc_foundation)

voc_library(voc_rvc_model_tools_api)
target_sources(voc_rvc_model_tools_api PUBLIC FILE_SET CXX_MODULES BASE_DIRS rvc/contracts FILES
    rvc/contracts/model_tools_api.ixx)
target_link_libraries(voc_rvc_model_tools_api PUBLIC voc_rvc_service_modules)

# GSV 纯项目合同（请求/权重/缓存键/音频解码数据类型/服务门面声明），不依赖
# Torch 或模型实现；模型运行时实现这些模块中的非内联符号，工作流只链接本合同。
# R19 分层：gsv.contracts 只含纯值类型；gsv.service 含推理服务接口与插件 C ABI（@layer 标记）；
# gsv_api.ixx 作为兼容门面 export import 前两者，既有 import gsv 调用方不变。
voc_library(voc_gsv_contracts)
target_sources(voc_gsv_contracts PUBLIC FILE_SET CXX_MODULES BASE_DIRS gsv/contracts FILES
    gsv/contracts/gsv_api.ixx
    gsv/contracts/gsv_contracts.ixx
    gsv/contracts/gsv_service_api.ixx
    gsv/contracts/cache.ixx
    gsv/contracts/core/core_api.ixx)
target_link_libraries(voc_gsv_contracts PUBLIC voc_foundation)
