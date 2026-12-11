function(voc_install_ct2_cpu)
    set(VOC_CT2_CPU_SOURCE "${CPP_LIBS_ROOT}/../../../src/CTranslate2-4.9.1" CACHE PATH
        "本地 CTranslate2 4.9.1 源码目录，包含 cpu_features、spdlog 和 ruy 子模块")
    foreach (input IN ITEMS CMakeLists.txt python/ctranslate2/version.py
            third_party/cpu_features/CMakeLists.txt third_party/spdlog/CMakeLists.txt
            third_party/ruy/CMakeLists.txt third_party/ruy/third_party/cpuinfo/CMakeLists.txt)
        if (NOT EXISTS "${VOC_CT2_CPU_SOURCE}/${input}")
            message(FATAL_ERROR "CPU SDK 尚未安装，本地源码缺少 ${input}。请设置 VOC_CT2_CPU_SOURCE 或 VOC_CT2_CPU_ROOT。")
        endif ()
    endforeach ()
    file(STRINGS "${VOC_CT2_CPU_SOURCE}/python/ctranslate2/version.py" version
        REGEX "^__version__ = \"4[.]9[.]1\"$")
    if (NOT version)
        message(FATAL_ERROR "VOC_CT2_CPU_SOURCE 需要 CTranslate2 4.9.1：${VOC_CT2_CPU_SOURCE}")
    endif ()
    find_path(ct2_blas_include cblas.h PATHS "${OPENBLAS_ROOT}/include"
        PATH_SUFFIXES openblas NO_DEFAULT_PATH NO_CACHE REQUIRED)

    # Isolate the upstream project's options, outputs and cleanup from the host.
    set(work "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/voc-ct2-sdk")
    file(REAL_PATH "${VOC_CT2_CPU_SOURCE}" source)
    file(REAL_PATH "${VOC_CT2_CPU_ROOT}" destination)
    foreach (path IN ITEMS "${source}" "${destination}")
        cmake_path(IS_PREFIX work "${path}" NORMALIZE inside_work)
        if (inside_work)
            message(FATAL_ERROR "CTranslate2 源码及安装位置应位于临时构建目录之外：${path}")
        endif ()
    endforeach ()
    set(generator_args -G "${CMAKE_GENERATOR}")
    if (CMAKE_GENERATOR_PLATFORM)
        list(APPEND generator_args -A "${CMAKE_GENERATOR_PLATFORM}")
    endif ()
    if (CMAKE_GENERATOR_TOOLSET)
        list(APPEND generator_args -T "${CMAKE_GENERATOR_TOOLSET}")
    endif ()
    message(STATUS "从本机源码构建 CPU CTranslate2：${source}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/sdk" -B "${work}"
        ${generator_args} "-DCMAKE_GENERATOR_INSTANCE=${CMAKE_GENERATOR_INSTANCE}"
        "-DVOC_CT2_CPU_SOURCE=${source}" "-DOPENBLAS_INCLUDE_DIR=${ct2_blas_include}"
        "-DOPENBLAS_LIBRARY=${OPENBLAS_ROOT}/lib/openblas.lib" -DCMAKE_BUILD_TYPE=Release
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${work}" --config Release
        --target voc_ct2_archives --parallel 16 COMMAND_ERROR_IS_FATAL ANY)

    file(GLOB ruy_archives "${work}/lib/ruy_*.lib")
    execute_process(COMMAND "${CMAKE_AR}" /NOLOGO /MACHINE:X64 "/OUT:${work}/lib/ruy.lib"
        ${ruy_archives} COMMAND_ERROR_IS_FATAL ANY)
    file(COPY "${source}/include" DESTINATION "${destination}")
    file(MAKE_DIRECTORY "${destination}/licenses")
    foreach (entry IN ITEMS cpu_features ruy ruy/third_party/cpuinfo ruy/third_party/cpuinfo/deps/clog spdlog)
        get_filename_component(name "${entry}" NAME)
        file(COPY_FILE "${source}/third_party/${entry}/LICENSE" "${destination}/licenses/${name}.txt")
    endforeach ()
    file(COPY_FILE "${source}/LICENSE" "${destination}/licenses/CTranslate2.txt")
    foreach (name IN ITEMS ruy cpu_features cpuinfo clog ctranslate2)
        file(INSTALL "${work}/lib/${name}.lib" DESTINATION "${destination}/lib")
    endforeach ()
    file(REMOVE_RECURSE "${work}")
endfunction()
