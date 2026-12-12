# Keep the desktop distribution separate from the installable SDKs.
set(voc_runtime COMPONENT VocRuntime EXCLUDE_FROM_ALL)
get_filename_component(workspace "${PROJECT_SOURCE_DIR}/.." ABSOLUTE)
set(dist_dir "${workspace}/dist/voc")

install(CODE "
    cmake_path(CONVERT \"\${CMAKE_INSTALL_PREFIX}\" TO_CMAKE_PATH_LIST CMAKE_INSTALL_PREFIX NORMALIZE)
    if (CMAKE_INSTALL_PREFIX STREQUAL \"${dist_dir}\" AND \"\$ENV{DESTDIR}\" STREQUAL \"\")
        file(LOCK \"${workspace}/dist/.voc-package.lock\" GUARD PROCESS)
    endif ()" ${voc_runtime})
install(TARGETS voc RUNTIME DESTINATION . ${voc_runtime})
install(FILES "${VOC_FUNASR_SOURCE_DIR}/LICENSE" DESTINATION funasr RENAME LICENSE.FunASR.txt ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/inference/backends/llama_cpp/LICENSE.llama.cpp.txt"
    DESTINATION funasr ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/models/onnxruntime/ct_transformer/LICENSE.sherpa-onnx.txt"
    DESTINATION . ${voc_runtime})
install(FILES "${CMAKE_CURRENT_LIST_DIR}/README.txt" DESTINATION . ${voc_runtime})
if (voc_gpu_targets)
    install(TARGETS ${voc_gpu_targets} RUNTIME DESTINATION . ${voc_runtime})
    foreach (dll IN ITEMS cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll)
        install(FILES "${VOC_BIN_DIR}/${dll}" DESTINATION . OPTIONAL ${voc_runtime})
    endforeach ()
endif ()
install(FILES "${VOC_OPENMP_RUNTIME}" DESTINATION . ${voc_runtime})
install(FILES "${VOC_BIN_DIR}/COPYING.libsndfile"
    DESTINATION . OPTIONAL ${voc_runtime})
install(FILES "${RVC_FFMPEG_ROOT}/LICENSE.txt" DESTINATION . RENAME LICENSE.FFmpeg.txt ${voc_runtime})
if (TARGET rvc AND EXISTS "${RVC_YAML_ROOT}/lib/yaml-cpp.lib" AND EXISTS "${RVC_YAML_ROOT}/include/yaml-cpp/yaml.h")
    install(FILES "${PROJECT_SOURCE_DIR}/resources/rvc/LICENSE.yaml-cpp.txt" DESTINATION . ${voc_runtime})
endif ()

install(FILES "${PROJECT_SOURCE_DIR}/resources/rvc/pymss/LICENSE.PyMSS.txt" DESTINATION . ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/resources/gsv/LICENSE" DESTINATION .
    RENAME LICENSE.GPT-SoVITS.txt ${voc_runtime})
install(FILES "${workspace}/LICENSE.OpenJTalk.txt" "${workspace}/LICENSE.g2pk2.txt"
    "${workspace}/LICENSE.fastText.txt" DESTINATION . ${voc_runtime})
if (EXISTS "${CPP_LIBS_ROOT}/tojyutping/licenses/LICENSE")
    install(FILES "${CPP_LIBS_ROOT}/tojyutping/licenses/LICENSE" DESTINATION .
        RENAME LICENSE.ToJyutping.txt ${voc_runtime})
else ()
    install(FILES "${workspace}/LICENSE.ToJyutping.txt" DESTINATION . ${voc_runtime})
endif ()
set(ort_licenses "${CPP_LIBS_ROOT}/onnxruntime/licenses")
if (EXISTS "${ort_licenses}/LICENSE")
    install(FILES "${ort_licenses}/LICENSE" DESTINATION . RENAME LICENSE.ONNXRuntime.txt ${voc_runtime})
    install(FILES "${ort_licenses}/ThirdPartyNotices.txt" DESTINATION . RENAME NOTICES.ONNXRuntime.txt ${voc_runtime})
endif ()

configure_file(package_extras.cmake.in package_extras.cmake @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/package_extras.cmake" ${voc_runtime})

add_custom_target(voc_package
    COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
        --component VocRuntime --prefix "${dist_dir}"
    DEPENDS voc_bundle
    COMMENT "Packaging voc in ${dist_dir}"
    VERBATIM)
