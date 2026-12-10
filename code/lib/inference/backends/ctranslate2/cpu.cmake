option(VOC_BUILD_CT2_CPU "构建纯 CPU CTranslate2 静态后端" ON)

if (VOC_BUILD_CT2_CPU)
    function(voc_build_ctranslate2_cpu)
        include(FetchContent)
        FetchContent_Declare(voc_ct2_cpu
            GIT_REPOSITORY https://github.com/OpenNMT/CTranslate2.git
            GIT_TAG v4.9.1
            GIT_SHALLOW TRUE
            GIT_SUBMODULES third_party/cpu_features third_party/ruy third_party/spdlog)

        # The VS generator can leave the processor unset. CT2 and cpuinfo use it for ISA dispatch.
        set(CMAKE_SYSTEM_PROCESSOR AMD64)
        # Ruy's bundled clog uses an older policy version.
        set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_CLI OFF)
        set(BUILD_TESTS OFF)
        set(WITH_CUDA OFF)
        set(WITH_CUDNN OFF)
        set(WITH_HIP OFF)
        set(WITH_MKL OFF)
        set(WITH_OPENBLAS ON)
        set(WITH_RUY ON)
        set(OPENMP_RUNTIME NONE)
        find_path(OPENBLAS_INCLUDE_DIR cblas.h PATHS "${OPENBLAS_ROOT}/include"
            PATH_SUFFIXES openblas NO_DEFAULT_PATH NO_CACHE REQUIRED)
        set(OPENBLAS_LIBRARY "${OPENBLAS_ROOT}/lib/openblas.lib")
        FetchContent_MakeAvailable(voc_ct2_cpu)
    endfunction()

    voc_build_ctranslate2_cpu()
    add_library(voc_ct2_cpu STATIC lib/inference/backends/ctranslate2/whisper_session.cpp)
    target_include_directories(voc_ct2_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    # CT2 public headers require permissive MSVC compilation, as on the CUDA bridge.
    target_compile_options(voc_ct2_cpu PRIVATE /utf-8 /permissive)
    set_target_properties(voc_ct2_cpu PROPERTIES CXX_STANDARD 20 CXX_SCAN_FOR_MODULES OFF)
    target_link_libraries(voc_ct2_cpu PRIVATE ctranslate2)
endif()
