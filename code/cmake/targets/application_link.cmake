target_include_directories(voc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(voc PRIVATE tvlib voc_torch voc_mkui voc_foundation
    gsv_engine gsv_core gsv_frontend gsv_checkpoint_io
    winmm ole32 shell32 shlwapi uuid comctl32 dwmapi)
# 主 exe 永远只链 CPU 版 GSV；CUDA 版只存在于 gsv_gpu.dll（lib/inference/models/gsv/common 的 *_cuda 目标）。
message(STATUS "gsv_engine: 主 exe 使用 CPU 版（VOC_BUILD_GSV_GPU=${VOC_BUILD_GSV_GPU} 只影响 gsv_gpu.dll）")
if (TARGET rvc::engine)
    target_link_libraries(voc PRIVATE rvc::engine)
else ()
    target_link_libraries(voc PRIVATE gsv_checkpoint_io)
endif ()
if (TARGET rvc_train)
    target_link_libraries(voc PRIVATE rvc_train)
endif ()
target_compile_options(voc PRIVATE ${VOC_COMPILE_OPTIONS} /wd4267 /wd4244 /wd4305 /wd4309)
target_compile_definitions(voc PRIVATE UNICODE _UNICODE)

# 桌面应用：隐藏控制台（入口仍是标准 main()，用 /ENTRY 指定 CRT 启动桩）
set_target_properties(voc PROPERTIES WIN32_EXECUTABLE TRUE)
target_sources(voc PRIVATE FILE_SET CXX_MODULES BASE_DIRS app/gui
    FILES app/gui/application.ixx app/gui/shell/page_registry.ixx app/gui/tasks/ui_dispatcher.ixx)
target_link_libraries(voc PRIVATE voc_std)
set_target_properties(voc PROPERTIES CXX_SCAN_FOR_MODULES ON)
# /STACK 与 /WHOLEARCHIVE 由 tvlib 的 INTERFACE 链接选项提供（链接 tvlib 时一并带入）
target_link_options(voc PRIVATE
    /ENTRY:mainCRTStartup
    /GUARD:CF)

set_target_properties(voc PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${VOC_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${VOC_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOC_BIN_DIR}")
