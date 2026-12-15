cmake_minimum_required(VERSION 4.5)

# 独立工程设置（原 ../../msvc.cmake 内联；与主工程保持相同 MSVC 选项与 /MT ABI）。
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if (NOT CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()
function(voc_configure_msvc target)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/permissive-;/Zc:preprocessor;/EHsc;/bigobj;/W3;/wd4267;/wd4244;/wd4305;/wd4309;/wd4005;/wd4068>")
    target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES
        _CRT_SECURE_NO_WARNINGS
        _SILENCE_CXX23_DENORM_DEPRECATION_WARNING _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS)
endfunction()
project(ct2_translation_consumer LANGUAGES CXX)

add_executable(ct2_translation_consumer main.cpp)
voc_configure_msvc(ct2_translation_consumer)
set(ct2_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../backend/inference/backends/ctranslate2")
target_sources(ct2_translation_consumer PRIVATE FILE_SET CXX_MODULES
    BASE_DIRS "${ct2_dir}" FILES "${ct2_dir}/translation_gpu.ixx")
