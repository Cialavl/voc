option(VOC_BUNDLE_GPU "检测到 CUDA Toolkit 时构建并部署四个 GPU 引擎 DLL" ON)
set(voc_auto_gpu_bundle OFF)
if (TARGET voc_gpu_engines)
    get_target_property(voc_release_engines voc_gpu_engines MANUALLY_ADDED_DEPENDENCIES)
elseif (VOC_BUNDLE_GPU)
    if (CUDAToolkit_FOUND AND CUDAToolkit_VERSION_MAJOR EQUAL 13
        AND EXISTS "${CUDA_INCLUDE_DIR}/cuda_runtime.h"
        AND EXISTS "${CUDA_LIB_DIR}/cudart_static.lib")
        set(voc_auto_gpu_bundle ON)
        set(voc_release_engines voc_ggml_gpu voc_ct2_gpu voc_torch_gpu voc_onnxruntime_gpu)
        message(STATUS "voc: 检测到 CUDA Toolkit ${CUDAToolkit_VERSION}，将在 voc.exe 构建成功后构建四个 GPU DLL")
    else ()
        message(STATUS "voc: 未检测到兼容的 CUDA Toolkit，跳过 GPU DLL 构建与部署")
    endif ()
endif ()

add_custom_target(voc_bundle ALL DEPENDS voc VERBATIM)

if (NOT voc_auto_gpu_bundle)
    return()
endif ()
# The executable and the GPU module use different engine variants and caches.
get_filename_component(bundle_output "${VOC_OUTPUT_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
set(gpu_build "${CMAKE_BINARY_DIR}/gpu")
if (CMAKE_CONFIGURATION_TYPES)
    string(APPEND gpu_build "/$<CONFIG>")
endif ()
set(gpu_output "${bundle_output}/gpu")
set(gpu_dlls)
foreach (engine IN LISTS voc_release_engines)
    list(APPEND gpu_dlls "${gpu_output}${voc_config_subdir}/bin/${engine}${CMAKE_SHARED_LIBRARY_SUFFIX}")
endforeach ()

set(gpu_configure_args
    -S "${PROJECT_SOURCE_DIR}"
    -B "${gpu_build}"
    -G Ninja
    "-DCMAKE_MAKE_PROGRAM:FILEPATH=${CMAKE_MAKE_PROGRAM}"
    "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
    "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    "-DVOC_OUTPUT_ROOT:PATH=${gpu_output}"
    "-DCMAKE_BUILD_TYPE:STRING=$<CONFIG>"
    -DVOC_GPU_BUILD_ONLY:BOOL=ON
    -DTVLIB_WITH_CUDA:BOOL=OFF
    -DRVC_WITH_CUDA:BOOL=ON
    -DVOC_BUILD_CT2_CPU:BOOL=OFF
    -DVOC_BUILD_VOC_CT2:BOOL=ON
    -DVOC_BUILD_ORT_GPU:BOOL=ON
    -DVOC_CT2_STATIC:BOOL=ON
    -DVOC_BUILD_VOC_GPU:BOOL=ON
    -DVOC_BUILD_GSV_GPU:BOOL=ON
    -DVOC_BUILD_RVC_GPU:BOOL=ON
    -DVOC_BUILD_RVC_TRAIN_GPU:BOOL=ON
    -DVOC_BUILD_RVC_REALTIME_GPU:BOOL=ON)

foreach (setting IN ITEMS CMAKE_TOOLCHAIN_FILE
        CPP_LIBS_ROOT LIBTORCH_ROOT CUDAToolkit_ROOT CUDA_INCLUDE_DIR CUDA_LIB_DIR ONEMPI_LIB_DIR OPENBLAS_ROOT
        GSV_ROOT VOC_GSV_DEPS_ROOT VOC_SOXR_ROOT VOC_GPU_WHISPER_ROOT VOC_LLAMA_ROOT VOC_FUNASR_SOURCE_DIR VOC_CT2_STATIC_ROOT VOC_CT2_IOMP_LIB
        GSV_OPENJTALK_SDK GSV_FASTTEXT_SDK GSV_SNDFILE_ROOT RVC_FFMPEG_ROOT RVC_SOXR_ROOT RVC_YAML_ROOT)
    if (DEFINED ${setting})
        list(APPEND gpu_configure_args "-D${setting}=${${setting}}")
    endif ()
endforeach ()

add_custom_command(TARGET voc_bundle POST_BUILD
    COMMAND "${CMAKE_COMMAND}" ${gpu_configure_args}
    COMMAND "${CMAKE_COMMAND}" --build "${gpu_build}" --config "$<CONFIG>" --target voc_gpu_engines --parallel 16
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${gpu_dlls} "$<TARGET_FILE_DIR:voc>"
    COMMENT "Building the GPU engines after voc.exe"
    VERBATIM)
