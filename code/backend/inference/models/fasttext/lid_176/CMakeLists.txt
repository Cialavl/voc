# 优先用 C:\Cpp_Libs 里已经编译好的 /MT 静态包（fastText 0.9.2，MSVC 14.52）。
set(GSV_FASTTEXT_SDK "${CPP_LIBS_ROOT}/fasttext" CACHE PATH
    "预编译 fastText 静态包（fasttext.lib + include）")
set(GSV_FASTTEXT_PREBUILT FALSE)
if (EXISTS "${GSV_FASTTEXT_SDK}/include/fasttext.h" AND EXISTS "${GSV_FASTTEXT_SDK}/lib/fasttext.lib")
    add_library(fasttext INTERFACE)
    target_include_directories(fasttext INTERFACE "${GSV_FASTTEXT_SDK}/include")
    target_link_libraries(fasttext INTERFACE "${GSV_FASTTEXT_SDK}/lib/fasttext.lib")
    set(GSV_FASTTEXT_PREBUILT TRUE)
    message(STATUS "fasttext: 使用预编译包 ${GSV_FASTTEXT_SDK}")
else ()
    set(GSV_FASTTEXT_SOURCE "${PROJECT_SOURCE_DIR}/backend/inference/models/gsv/common/out/deps/fasttext_predict-0.9.2.4"
        CACHE PATH "Native fastText prediction sources")
    if (NOT EXISTS "${GSV_FASTTEXT_SOURCE}/src/fasttext.h")
        message(FATAL_ERROR "缺少本地 fastText。请设置 GSV_FASTTEXT_SDK 或 GSV_FASTTEXT_SOURCE。")
    endif ()
    file(GLOB GSV_FASTTEXT_SOURCES "${GSV_FASTTEXT_SOURCE}/src/*.cc")
    message(STATUS "fasttext: 从源码构建（${GSV_FASTTEXT_SOURCE}）")
endif ()


add_library(voc_fasttext_lid176 STATIC model.cpp)
target_sources(voc_fasttext_lid176 PUBLIC FILE_SET CXX_MODULES FILES model.ixx)
if (GSV_FASTTEXT_PREBUILT)
    target_link_libraries(voc_fasttext_lid176 PRIVATE fasttext)
else ()
    target_sources(voc_fasttext_lid176 PRIVATE ${GSV_FASTTEXT_SOURCES})
    target_include_directories(voc_fasttext_lid176 PRIVATE "${GSV_FASTTEXT_SOURCE}/src")
endif ()
