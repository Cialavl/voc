include(FetchContent)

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
    set(GSV_FASTTEXT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/out/deps/fasttext_predict-0.9.2.4"
        CACHE PATH "Native fastText prediction sources")
    if (NOT EXISTS "${GSV_FASTTEXT_SOURCE}/src/fasttext.h")
        FetchContent_Declare(gsv_fasttext
            URL "https://files.pythonhosted.org/packages/fc/0e/9defbb9385bcb1104cc1d686a14f7d9fafe5fe43f220cccb00f33d91bb47/fasttext_predict-0.9.2.4.tar.gz"
            URL_HASH SHA256=18a6fb0d74c7df9280db1f96cb75d990bfd004fa9d669493ea3dd3d54f84dbc7)
        FetchContent_MakeAvailable(gsv_fasttext)
        set(GSV_FASTTEXT_SOURCE "${gsv_fasttext_SOURCE_DIR}")
    endif ()
    file(GLOB GSV_FASTTEXT_SOURCES "${GSV_FASTTEXT_SOURCE}/src/*.cc")
    message(STATUS "fasttext: 从源码构建（${GSV_FASTTEXT_SOURCE}）")
endif ()

# fastText 直接编进每个 gsv_frontend 变体（CPU / CUDA 各一份），或用预编译静态库
function(gsv_attach_fasttext target)
    if (GSV_FASTTEXT_PREBUILT)
        target_link_libraries(${target} PUBLIC fasttext)
    else ()
        target_sources(${target} PRIVATE ${GSV_FASTTEXT_SOURCES})
        target_include_directories(${target} PRIVATE "${GSV_FASTTEXT_SOURCE}/src")
    endif ()
endfunction()
