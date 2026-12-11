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
install(TARGETS voc_funasr_native RUNTIME DESTINATION . ${voc_runtime})
install(FILES "${VOC_BIN_DIR}/funasr/punc/sherpa-onnx-c-api.dll" "${VOC_BIN_DIR}/funasr/punc/onnxruntime.dll"
    DESTINATION funasr/punc ${voc_runtime})
install(FILES "${VOC_BIN_DIR}/funasr/punc/onnxruntime.dll" DESTINATION . ${voc_runtime})
install(FILES "${VOC_FUNASR_SOURCE_DIR}/LICENSE" DESTINATION funasr RENAME LICENSE.FunASR.txt ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/inference/backends/llama_cpp/LICENSE.llama.cpp.txt"
    DESTINATION funasr ${voc_runtime})
install(FILES "${PROJECT_SOURCE_DIR}/backend/inference/backends/sherpa_onnx/LICENSE.sherpa-onnx.txt"
    DESTINATION funasr/punc ${voc_runtime})
install(FILES "${CMAKE_CURRENT_LIST_DIR}/README.txt" DESTINATION . ${voc_runtime})
foreach (engine IN LISTS voc_release_engines)
    install(FILES "${VOC_BIN_DIR}/${engine}${CMAKE_SHARED_LIBRARY_SUFFIX}" DESTINATION . ${voc_runtime})
endforeach ()
if (voc_ggml_gpu IN_LIST voc_release_engines OR voc_ct2_gpu IN_LIST voc_release_engines
    OR voc_torch_gpu IN_LIST voc_release_engines)
    foreach (dll IN ITEMS ctranslate2.dll cublas64_13.dll cublasLt64_13.dll cudart64_13.dll
            nvrtc64_130_0.dll nvrtc-builtins64_133.dll)
        install(FILES "${VOC_BIN_DIR}/${dll}" DESTINATION . OPTIONAL ${voc_runtime})
    endforeach ()
endif ()
install(FILES "${VOC_BIN_DIR}/libiomp5md.dll" "${VOC_BIN_DIR}/COPYING.libsndfile"
    DESTINATION . OPTIONAL ${voc_runtime})
install(DIRECTORY "${VOC_BIN_DIR}/onnxruntime-cpu" DESTINATION . OPTIONAL ${voc_runtime})
if (voc_onnxruntime_gpu IN_LIST voc_release_engines)
    install(DIRECTORY "${VOC_BIN_DIR}/onnxruntime-directml" DESTINATION . OPTIONAL ${voc_runtime})
endif ()
install(DIRECTORY "${VOC_BIN_DIR}/media" DESTINATION . OPTIONAL ${voc_runtime}
    PATTERN "gsv_hubert_audio.dll" EXCLUDE)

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

if (TARGET voc_bundle)
    set(package_dependency voc_bundle)
else ()
    set(package_dependency voc)
endif ()
add_custom_target(voc_package
    COMMAND "${CMAKE_COMMAND}" --install "${PROJECT_BINARY_DIR}" --config "$<CONFIG>"
        --component VocRuntime --prefix "${dist_dir}"
    DEPENDS ${package_dependency}
    COMMENT "Packaging voc in ${dist_dir}"
    VERBATIM)
