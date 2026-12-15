# CTranslate2 CPU/GPU 引擎、SDK 头兼容层与翻译 GPU 插件（原 cpu/gpu/sdk_headers/translation_plugin.cmake 合并到此）。
voc_library(voc_ct2_api)
target_sources(voc_ct2_api PUBLIC FILE_SET CXX_MODULES FILES model.ixx)

# CT2 4.9.1 defines AttentionLayer's destructor before RotaryEmbeddings is
# complete. Keep the SDK's layout and inline ABI while compiling its C++23 users.
function(voc_ct2_sdk_headers target include_dir)
    set(relative_header ctranslate2/layers/attention_layer.h)
    set(header "${include_dir}/${relative_header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
    file(READ "${header}" source)
    if (source MATCHES "virtual ~AttentionLayer\\(\\) \\{\\};" )
        string(REPLACE "virtual ~AttentionLayer() {};" "virtual ~AttentionLayer();"
            source "${source}")
        string(APPEND source "\ninline ctranslate2::layers::AttentionLayer::~AttentionLayer() = default;\n")
        set(overlay "${CMAKE_CURRENT_BINARY_DIR}/ct2-headers/${target}")
        file(CONFIGURE OUTPUT "${overlay}/${relative_header}" CONTENT "${source}" @ONLY)
        target_include_directories(${target} BEFORE PRIVATE "${overlay}")
    endif ()
    target_include_directories(${target} PRIVATE "${include_dir}")
endfunction()

# ---- CPU 引擎（原 cpu.cmake）----
set(VOC_CT2_CPU_ROOT "${CPP_LIBS_ROOT}/ctranslate2-4.9.1-cpu-static-openblas" CACHE PATH
    "CTranslate2 4.9.1 CPU 静态 SDK（x64 /MT，OpenBLAS 和 Ruy）")
set(ct2_cpu_libraries)
foreach (name IN ITEMS ctranslate2 ruy cpu_features cpuinfo clog)
    list(APPEND ct2_cpu_libraries "${VOC_CT2_CPU_ROOT}/lib/${name}.lib")
endforeach ()
message(STATUS "CTranslate2 CPU: ${VOC_CT2_CPU_ROOT}")
add_library(voc_ct2_cpu STATIC model.cpp)
voc_configure_msvc(voc_ct2_cpu)
target_link_libraries(voc_ct2_cpu PUBLIC voc_ct2_api)
target_link_libraries(voc_ct2_cpu PRIVATE ${ct2_cpu_libraries} "${OPENBLAS_ROOT}/lib/openblas.lib")
voc_ct2_sdk_headers(voc_ct2_cpu "${VOC_CT2_CPU_ROOT}/include")

# ---- CUDA 引擎与翻译 GPU 插件（原 gpu.cmake + translation_plugin.cmake）----
if (voc_ct2_gpu IN_LIST voc_gpu_targets)
    add_library(voc_ct2_cuda_runtime STATIC model.cpp)
    voc_configure_msvc(voc_ct2_cuda_runtime)
    target_link_libraries(voc_ct2_cuda_runtime PUBLIC voc_ct2_api)
    target_compile_definitions(voc_ct2_cuda_runtime PRIVATE VOC_CT2_LEGACY_MKL_COMPAT)
    voc_ct2_sdk_headers(voc_ct2_cuda_runtime "${VOC_CT2_STATIC_ROOT}/include")
    target_link_libraries(voc_ct2_cuda_runtime PRIVATE
        "${VOC_CT2_STATIC_ROOT}/lib/ctranslate2.lib"
        "${VOC_CT2_STATIC_ROOT}/lib/cpu_features.lib"
        "${ONEMPI_LIB_DIR}/libiomp5md.lib"
        "${OPENBLAS_ROOT}/lib/openblas.lib"
        CUDA::cudart_static CUDA::cublas CUDA::cublasLt
        "${CUDAToolkit_LIBRARY_DIR}/cudadevrt.lib"
        delayimp.lib)
    target_link_options(voc_ct2_cuda_runtime INTERFACE
        /NODEFAULTLIB:LIBOMP
        /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll
        /IGNORE:4199 /STACK:16777216)

    # GPU translation plugin assembly: a composition root shared with Whisper CT2 GPU ABI;
    # all translation sources and their SDK usage belong to the CT2 backend directory.
    voc_add_gpu_engine(voc_ct2_gpu)
    target_sources(voc_ct2_gpu PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/translation_gpu.cpp"
        PRIVATE FILE_SET CXX_MODULES BASE_DIRS "${CMAKE_CURRENT_LIST_DIR}"
        FILES "${CMAKE_CURRENT_LIST_DIR}/translation_gpu.ixx")
    target_compile_definitions(voc_ct2_gpu PRIVATE VOC_GPU_HAS_CT2=1)
    target_link_libraries(voc_ct2_gpu PRIVATE voc_ct2_cuda_runtime)
    voc_ct2_sdk_headers(voc_ct2_gpu "${VOC_CT2_STATIC_ROOT}/include")
endif ()
