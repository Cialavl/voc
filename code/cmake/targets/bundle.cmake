option(VOC_BUNDLE_GPU "在主程序构建后构建和部署各推理引擎的 GPU DLL" OFF)
if (NOT VOC_BUNDLE_GPU OR TARGET voc_gpu_engines)
    return()
endif ()

# The executable and the GPU module use different engine variants and caches.
get_filename_component(bundle_output "${VOC_OUTPUT_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
set(gpu_build "${bundle_output}/build/voc_modules")
set(gpu_output "${bundle_output}/gpu")

set(gpu_configure_args
    -S "${CMAKE_CURRENT_SOURCE_DIR}"
    -B "${gpu_build}"
    -G "${CMAKE_GENERATOR}"
    "-DVOC_OUTPUT_ROOT:PATH=${gpu_output}"
    -DVOC_GPU_BUILD_ONLY:BOOL=ON
    -DVOC_BUNDLE_GPU:BOOL=OFF
    -DTVLIB_WITH_CUDA:BOOL=OFF
    -DRVC_WITH_CUDA:BOOL=ON
    -DVOC_WHISPER_CUDA:BOOL=OFF
    -DVOC_BUILD_CT2_CPU:BOOL=OFF
    -DVOC_BUILD_VOC_CT2:BOOL=ON
    -DVOC_BUILD_ORT_GPU:BOOL=ON
    -DVOC_CT2_STATIC:BOOL=ON
    -DVOC_BUILD_VOC_GPU:BOOL=ON
    -DVOC_BUILD_GSV_GPU:BOOL=ON
    -DVOC_BUILD_RVC_GPU:BOOL=ON
    -DVOC_BUILD_RVC_TRAIN_GPU:BOOL=ON
    -DVOC_BUILD_RVC_REALTIME_GPU:BOOL=ON
    -DRVC_BUILD_CLI:BOOL=OFF
    -DRVC_BUILD_API:BOOL=OFF
    -DRVC_BUILD_WORKER:BOOL=OFF)

if (CMAKE_GENERATOR_PLATFORM)
    list(APPEND gpu_configure_args -A "${CMAKE_GENERATOR_PLATFORM}")
endif ()
if (CMAKE_GENERATOR_TOOLSET)
    list(APPEND gpu_configure_args -T "${CMAKE_GENERATOR_TOOLSET}")
endif ()
foreach (setting IN ITEMS CMAKE_GENERATOR_INSTANCE CMAKE_TOOLCHAIN_FILE
        CPP_LIBS_ROOT LIBTORCH_ROOT CUDA_INCLUDE_DIR CUDA_LIB_DIR ONEMPI_LIB_DIR OPENBLAS_ROOT
        GSV_ROOT VOC_GSV_DEPS_ROOT VOC_SOXR_ROOT VOC_GPU_WHISPER_ROOT VOC_CT2_STATIC_ROOT VOC_CT2_IOMP_LIB
        GSV_OPENJTALK_SDK GSV_FASTTEXT_SDK RVC_SOXR_ROOT RVC_PYMSS_LIBTORCH RVC_PYMSS_NOTICES RVC_PYMSS_YAML_ROOT)
    if (DEFINED ${setting})
        list(APPEND gpu_configure_args "-D${setting}=${${setting}}")
    endif ()
endforeach ()

set(VOC_ORT_DML_ROOT "${bundle_output}/deps/onnxruntime-directml" CACHE PATH
    "ONNX Runtime DirectML x64 native libraries and notices for deployment")
set(ort_deployment_files)
foreach (file IN ITEMS onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll
        LICENSE.ONNXRuntime.txt NOTICE.ONNXRuntime.txt LICENSE.DirectML.txt
        LICENSE-CODE.DirectML.txt NOTICE.DirectML.txt)
    if (EXISTS "${VOC_ORT_DML_ROOT}/${file}")
        list(APPEND ort_deployment_files "${VOC_ORT_DML_ROOT}/${file}")
    endif ()
endforeach ()

set(deploy_ort_runtime)
if (ort_deployment_files)
    set(deploy_ort_runtime
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:voc>/onnxruntime-directml"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            ${ort_deployment_files} "$<TARGET_FILE_DIR:voc>/onnxruntime-directml")
endif ()

set(deploy_ort_cpu_runtime)
set(ort_cpu_sdk "${CPP_LIBS_ROOT}/onnxruntime")
if (EXISTS "${ort_cpu_sdk}/bin/onnxruntime.dll")
    set(ort_cpu_files "${ort_cpu_sdk}/bin/onnxruntime.dll")
    foreach (file IN ITEMS bin/onnxruntime_providers_shared.dll licenses/LICENSE licenses/ThirdPartyNotices.txt)
        if (EXISTS "${ort_cpu_sdk}/${file}")
            list(APPEND ort_cpu_files "${ort_cpu_sdk}/${file}")
        endif ()
    endforeach ()
    set(deploy_ort_cpu_runtime
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:voc>/onnxruntime-cpu"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            ${ort_cpu_files} "$<TARGET_FILE_DIR:voc>/onnxruntime-cpu")
endif ()

add_custom_target(voc_bundle ALL
    COMMAND "${CMAKE_COMMAND}" ${gpu_configure_args}
    COMMAND "${CMAKE_COMMAND}" --build "${gpu_build}" --config "$<CONFIG>" --target voc_gpu_engines --parallel 16
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${gpu_output}/bin/voc_ggml_gpu.dll"
        "${gpu_output}/bin/voc_ct2_gpu.dll"
        "${gpu_output}/bin/voc_torch_gpu.dll"
        "${gpu_output}/bin/voc_onnxruntime_gpu.dll"
        "$<TARGET_FILE_DIR:voc>"
    ${deploy_ort_runtime}
    ${deploy_ort_cpu_runtime}
    COMMENT "Building the GPU engines after voc.exe"
    USES_TERMINAL
    VERBATIM)
add_dependencies(voc_bundle voc)
