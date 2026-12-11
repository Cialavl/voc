option(VOC_BUNDLE_GPU "检测到 CUDA Toolkit 时构建并部署四个 GPU 引擎 DLL" ON)
if (TARGET voc_gpu_engines)
    get_target_property(voc_release_engines voc_gpu_engines MANUALLY_ADDED_DEPENDENCIES)
    return()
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
add_custom_target(voc_bundle ALL ${deploy_ort_cpu_runtime} DEPENDS voc VERBATIM)

if (NOT VOC_BUNDLE_GPU)
    return()
endif ()
if (NOT CUDAToolkit_FOUND OR NOT CUDAToolkit_VERSION_MAJOR EQUAL 13
    OR NOT EXISTS "${CUDA_INCLUDE_DIR}/cuda_runtime.h"
    OR NOT EXISTS "${CUDA_LIB_DIR}/cudart_static.lib")
    message(STATUS "voc: 未检测到兼容的 CUDA Toolkit，跳过 GPU DLL 构建与部署")
    return()
endif ()
message(STATUS "voc: 检测到 CUDA Toolkit ${CUDAToolkit_VERSION}，将在 voc.exe 构建成功后构建四个 GPU DLL")

# The executable and the GPU module use different engine variants and caches.
get_filename_component(bundle_output "${VOC_OUTPUT_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
set(gpu_build "${CMAKE_BINARY_DIR}/gpu")
set(gpu_output "${bundle_output}/gpu")
set(voc_release_engines voc_ggml_gpu voc_ct2_gpu voc_torch_gpu voc_onnxruntime_gpu)
set(gpu_dlls)
foreach (engine IN LISTS voc_release_engines)
    list(APPEND gpu_dlls "${gpu_output}/bin/${engine}${CMAKE_SHARED_LIBRARY_SUFFIX}")
endforeach ()

set(gpu_configure_args
    -S "${PROJECT_SOURCE_DIR}"
    -B "${gpu_build}"
    -G "${CMAKE_GENERATOR}"
    "-DVOC_OUTPUT_ROOT:PATH=${gpu_output}"
    "-DCMAKE_BUILD_TYPE:STRING=$<CONFIG>"
    -DVOC_GPU_BUILD_ONLY:BOOL=ON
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
    -DVOC_BUILD_RVC_REALTIME_GPU:BOOL=ON)

if (CMAKE_GENERATOR_PLATFORM)
    list(APPEND gpu_configure_args -A "${CMAKE_GENERATOR_PLATFORM}")
endif ()
if (CMAKE_GENERATOR_TOOLSET)
    list(APPEND gpu_configure_args -T "${CMAKE_GENERATOR_TOOLSET}")
endif ()
foreach (setting IN ITEMS CMAKE_GENERATOR_INSTANCE CMAKE_TOOLCHAIN_FILE
        CPP_LIBS_ROOT LIBTORCH_ROOT CUDAToolkit_ROOT CUDA_INCLUDE_DIR CUDA_LIB_DIR ONEMPI_LIB_DIR OPENBLAS_ROOT
        GSV_ROOT VOC_GSV_DEPS_ROOT VOC_SOXR_ROOT VOC_GPU_WHISPER_ROOT VOC_CT2_STATIC_ROOT VOC_CT2_IOMP_LIB
        GSV_OPENJTALK_SDK GSV_FASTTEXT_SDK GSV_SNDFILE_ROOT RVC_FFMPEG_ROOT RVC_SOXR_ROOT RVC_YAML_ROOT)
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

add_custom_command(TARGET voc_bundle POST_BUILD
    COMMAND "${CMAKE_COMMAND}" ${gpu_configure_args}
    COMMAND "${CMAKE_COMMAND}" --build "${gpu_build}" --config "$<CONFIG>" --target voc_gpu_engines --parallel 16
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${gpu_dlls} "$<TARGET_FILE_DIR:voc>"
    ${deploy_ort_runtime}
    COMMENT "Building the GPU engines after voc.exe"
    VERBATIM)
