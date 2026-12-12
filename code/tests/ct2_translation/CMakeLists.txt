cmake_minimum_required(VERSION 4.5)
include(../../msvc.cmake)
project(ct2_translation_consumer LANGUAGES CXX)

add_executable(ct2_translation_consumer main.cpp)
voc_configure_msvc(ct2_translation_consumer)
set(ct2_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../backend/inference/service/inference/ctranslate2")
target_sources(ct2_translation_consumer PRIVATE FILE_SET CXX_MODULES
    BASE_DIRS "${ct2_dir}" FILES "${ct2_dir}/translation_gpu.ixx")
