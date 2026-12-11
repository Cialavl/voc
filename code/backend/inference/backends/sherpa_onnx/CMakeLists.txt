include(cpu.cmake)

set(VOC_SHERPA_ONNX_ROOT "${CPP_LIBS_ROOT}/sherpa-onnx-1.12.20" CACHE PATH
    "Local x64 sherpa-onnx C API SDK")
target_include_directories(voc_sherpa_onnx_cpu SYSTEM INTERFACE "${VOC_SHERPA_ONNX_ROOT}/include")
set(sherpa_dll "${VOC_SHERPA_ONNX_ROOT}/lib/sherpa-onnx-c-api.dll")
set(ort_dll "${CPP_LIBS_ROOT}/onnxruntime/bin/onnxruntime.dll")
set(punc_dir "${VOC_BIN_DIR}/funasr/punc")
add_custom_command(OUTPUT "${punc_dir}/sherpa-onnx-c-api.dll" "${punc_dir}/onnxruntime.dll"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${punc_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${sherpa_dll}" "${ort_dll}" "${punc_dir}"
    DEPENDS "${sherpa_dll}" "${ort_dll}"
    VERBATIM)
add_custom_target(voc_punctuation_runtime DEPENDS "${punc_dir}/sherpa-onnx-c-api.dll" "${punc_dir}/onnxruntime.dll")
