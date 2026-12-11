file(GLOB_RECURSE gui_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
target_sources(voc PRIVATE ${gui_sources})
set(gui_sources "${gui_sources}" PARENT_SCOPE)

set(RVC_FAQ_FILE "${PROJECT_SOURCE_DIR}/resources/rvc/faq.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RVC_FAQ_FILE}")
file(READ "${RVC_FAQ_FILE}" RVC_FAQ_TEXT)
configure_file(pages/rvc/rvc_faq.ixx.in generated/rvc_faq.ixx @ONLY)
target_sources(voc PRIVATE FILE_SET faq TYPE CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_BINARY_DIR}/generated"
    FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/rvc_faq.ixx")
target_sources(voc PRIVATE FILE_SET gui_interfaces TYPE CXX_MODULES BASE_DIRS . FILES
    application.ixx
    desktop_state.ixx
    components/components_api.ixx
    pages/gsv/gsv_i18n.ixx
    pages/gsv/data_tools/annotation/page_gsv_annotation.ixx
    pages/gsv/data_tools/dataset/page_gsv_prepare.ixx
    pages/gsv/data_tools/enhancement/page_gsv_enhance.ixx
    pages/gsv/data_tools/slicing/page_gsv_slice.ixx
    pages/gsv/data_tools/transcription/page_gsv_asr.ixx
    pages/gsv/synthesis/synthesis_api.ixx
    pages/gsv/training/page_gsv_training.ixx
    pages/longcat/clone/page_studio.ixx
    pages/longcat/voice_library/page_library.ixx
    pages/longcat/workshop/slice_editor/page_slice_workbench.ixx
    pages/longcat/workshop/voice_batch/page_factory.ixx
    pages/outputs/page_results.ixx
    pages/rvc/page_rvc.ixx
    pages/rvc/realtime/page_realtime.ixx
    pages/rvc/training/page_train.ixx
    pages/system/logs/page.ixx
    pages/system/settings/page.ixx
    platform/platform_api.ixx
    shared_page_layout_templates/form_with_results.ixx
    shell/shell_api.ixx
    shell/page_registry.ixx
    tasks/ui_dispatcher.ixx
    theme/glyphs.ixx
    theme/theme_api.ixx)
