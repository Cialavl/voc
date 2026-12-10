file(GLOB_RECURSE VOC_GUI_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app/gui/*.cpp")
add_executable(voc app/main.cpp app/cli/entry.cpp ${VOC_GUI_SOURCES})
target_link_libraries(voc PRIVATE voc_application)

if (TARGET voc_gpu_engines)
    add_dependencies(voc voc_gpu_engines)
endif ()
if (VOC_BUILD_VOC_CT2 AND VOC_CT2_STATIC AND VOC_CT2_RUNTIME_ROOT)
    foreach (ct2_dep IN ITEMS
            cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll libiomp5md.dll)
        if (EXISTS "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}")
            add_custom_command(TARGET voc POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VOC_CT2_RUNTIME_ROOT}/bin/${ct2_dep}" "$<TARGET_FILE_DIR:voc>")
        endif ()
    endforeach ()
endif ()
set(RVC_FAQ_FILE "${CMAKE_CURRENT_SOURCE_DIR}/resources/rvc/faq.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RVC_FAQ_FILE}")
file(READ "${RVC_FAQ_FILE}" RVC_FAQ_TEXT)
configure_file(cmake/rvc_faq.hpp.in generated/rvc_faq.hpp @ONLY)
set_property(SOURCE app/gui/pages/rvc/pages_rvc.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GSV_SNDFILE_ROOT "${GSV_ROOT}/out/deps/libsndfile-1.2.2-win64" CACHE PATH "Native libsndfile SDK for Ogg decoding")
if(IS_DIRECTORY "${GSV_ROOT}/out/bin/media")
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE=${GSV_ROOT}/out/bin/media" "-DDESTINATION=$<TARGET_FILE_DIR:voc>/media"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_media.cmake"
        VERBATIM)
endif()
if(EXISTS "${GSV_SNDFILE_ROOT}/bin/sndfile.dll")
    add_custom_command(TARGET voc POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${GSV_SNDFILE_ROOT}/bin/sndfile.dll" "${GSV_SNDFILE_ROOT}/COPYING.libsndfile" "$<TARGET_FILE_DIR:voc>")
endif()
# gsv_gpu.dll 的动态加载封装（放在 src/gpu/ 但属于主 exe；/src/gpu/ 整体被排除，单独加入）
