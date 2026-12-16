set(gui_sources
    application.cpp
    components/widgets.cpp
    windows/annotation_window.cpp
    pages/gsv/data_tools/annotation/pages_gsv_annotation.cpp
    pages/gsv/data_tools/dataset/pages_gsv_prepare.cpp
    pages/gsv/data_tools/enhancement/pages_gsv_enhance.cpp
    pages/gsv/data_tools/slicing/pages_gsv_slice.cpp
    pages/gsv/data_tools/transcription/pages_gsv_asr.cpp
    pages/gsv/synthesis/pages_gsv.cpp
    pages/gsv/training/pages_gsv_training.cpp
    pages/longcat/clone/pages_studio.cpp
    pages/longcat/voice_library/pages_library.cpp
    pages/longcat/workshop/slice_editor/actions.cpp
    pages/longcat/workshop/slice_editor/page_slice_workbench.cpp
    pages/longcat/workshop/slice_editor/view.cpp
    pages/longcat/workshop/voice_batch/pages_factory.cpp
    pages/outputs/pages_results.cpp
    pages/rvc/faq/view.cpp
    pages/rvc/file_conversion/view.cpp
    pages/rvc/model_tools/view.cpp
    pages/rvc/pages_rvc.cpp
    pages/rvc/realtime/pages_realtime.cpp
    pages/rvc/separation/view.cpp
    pages/rvc/training/pages_train.cpp
    pages/system/logs/pages_log.cpp
    pages/system/settings/pages_settings.cpp
    platform/dialog_service.cpp
    platform/locale_font.cpp
    platform/open_path.cpp
    platform/window.cpp
    windows/navigation.cpp
    windows/main_window.cpp
    windows/status.cpp
    windows/commands.cpp
    testing/gui_checks.cpp
    testing/window_capture.cpp
    testing/slice_editor_checks.cpp
    testing/startup_hooks.cpp
    theme/theme.cpp)

set(RVC_FAQ_FILE "${PROJECT_SOURCE_DIR}/resources/rvc/faq.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RVC_FAQ_FILE}")
file(READ "${RVC_FAQ_FILE}" RVC_FAQ_TEXT)
configure_file(pages/rvc/rvc_faq.ixx.in generated/rvc_faq.ixx @ONLY)
target_sources(voc PRIVATE FILE_SET faq TYPE CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_BINARY_DIR}/generated"
    FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/rvc_faq.ixx")
set(gui_interfaces
    application.ixx
    pages/page_models.ixx
    testing/startup_hooks.ixx
    components/components_api.ixx
    pages/gsv/gsv_i18n.ixx
    windows/annotation_window.ixx
    windows/annotation_layout.ixx
    windows/annotation_session.ixx
    platform/annotation_playback.ixx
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
    windows/main_window.ixx
    windows/main_layout.ixx
    windows/page_catalog.ixx
    windows/destinations.ixx
    tasks/ui_dispatcher.ixx
    testing/gui_checks.ixx
    testing/window_capture.ixx
    theme/glyphs.ixx
    theme/theme_api.ixx)

target_sources(voc PRIVATE ${gui_sources}
    PRIVATE FILE_SET gui_interfaces TYPE CXX_MODULES BASE_DIRS . FILES ${gui_interfaces})
target_link_libraries(voc PRIVATE Mk::mkui)
