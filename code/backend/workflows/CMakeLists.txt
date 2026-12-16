voc_library(voc_application_api)
target_sources(voc_application_api PUBLIC FILE_SET CXX_MODULES FILES
    settings/workspace.ixx
    assets/catalog.ixx
    workshop/voice_export/workshop.ixx
    synthesis/longcat/longcat.ixx
    synthesis/gsv/synthesis.ixx
    conversion/conversion.ixx)
target_link_libraries(voc_application_api PUBLIC
    voc_gsv_synthesis_session voc_settings voc_assets voc_enhancement voc_workshop voc_training)

add_subdirectory(settings)

# 纯规则/请求规划/结果目录扫描：仅依赖设置、foundation 与服务契约，不依赖推理栈或 GUI，
# 可由无 GUI 的 CLI 检查目标独立链接和运行（见 tests/backend/workflow_checks.cpp）。
voc_library(voc_workflow_policy
    conversion/rvc_conversion_plan.cpp
    conversion/realtime_config.cpp
    synthesis/longcat/longcat_plan.cpp
    synthesis/gsv/gsv_plan.cpp
    assets/history/result_catalog.cpp
    # 日志、轻提示与模型工具控制器（模板，不依赖推理栈，CLI 检查可注入假 Runner）。
    app_log.cpp
    app_feedback.cpp)
target_sources(voc_workflow_policy PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    conversion/rvc_conversion_plan.ixx
    conversion/realtime_config.ixx
    synthesis/longcat/longcat_plan.ixx
    synthesis/gsv/gsv_plan.ixx
    assets/history/result_catalog.ixx
    app_log.ixx
    app_feedback.ixx
    controllers/rvc_model_tool_controller.ixx)
target_link_libraries(voc_workflow_policy PUBLIC voc_foundation voc_settings
    voc_rvc_service_modules voc_gsv_synthesis_contracts)

add_subdirectory(transcription)
add_subdirectory(assets)
add_subdirectory(synthesis)
add_subdirectory(conversion)
add_subdirectory(enhancement)
add_subdirectory(workshop)

voc_library(voc_application
    settings/workspace.cpp
    assets/catalog.cpp
    workshop/voice_export/voice_factory.cpp
    support.cpp)
target_link_libraries(voc_application PUBLIC voc_application_api voc_settings voc_assets voc_workshop
    voc_synthesis voc_conversion)

target_link_libraries(voc_application_api
    PUBLIC voc_longcat_service voc_audio voc_gsv_contracts voc_rvc_service_modules voc_rvc_model_tools_api voc_tasks
    voc_workflow_policy)

target_link_libraries(voc_application
    PRIVATE voc_audio)
