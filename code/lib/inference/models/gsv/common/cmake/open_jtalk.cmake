include(FetchContent)

# 优先用 C:\Cpp_Libs 里已经编译好的 /MT 静态包（MSVC 14.52，与本工程同工具链）；
# 没有预编译包时才回退到源码树 / FetchContent（离线环境也能编）。
set(GSV_OPENJTALK_SDK "${CPP_LIBS_ROOT}/openjtalk" CACHE PATH
    "预编译 Open JTalk 静态包（openjtalk.lib + hts_engine_API.lib + include）")
set(GSV_OPENJTALK_PREBUILT FALSE)
if (EXISTS "${GSV_OPENJTALK_SDK}/include/text2mecab.h" AND EXISTS "${GSV_OPENJTALK_SDK}/lib/openjtalk.lib")
    add_library(openjtalk INTERFACE)
    target_include_directories(openjtalk INTERFACE "${GSV_OPENJTALK_SDK}/include")
    target_link_libraries(openjtalk INTERFACE
        "${GSV_OPENJTALK_SDK}/lib/openjtalk.lib"
        "${GSV_OPENJTALK_SDK}/lib/hts_engine_API.lib"
        winmm)
    set(GSV_OPENJTALK_PREBUILT TRUE)
    message(STATUS "openjtalk: 使用预编译包 ${GSV_OPENJTALK_SDK}")
else ()
    set(GSV_OPENJTALK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/out/deps/pyopenjtalk-0.4.1/lib/open_jtalk/src"
        CACHE PATH "Open JTalk 1.11 native frontend source directory")
    if (NOT EXISTS "${GSV_OPENJTALK_SOURCE}/CMakeLists.txt")
        FetchContent_Declare(gsv_openjtalk
            URL "https://files.pythonhosted.org/packages/58/74/ccd31c696f047ba381f9b11a504bf1199756c3f30f3de64e3eeb83e10b4a/pyopenjtalk-0.4.1.tar.gz"
            URL_HASH SHA256=d5ada46f7fc2b52c1c79c273eb9668ff6ad7ab276a8db9d8be119ef93440f0dc
            SOURCE_SUBDIR lib/open_jtalk/src)
        FetchContent_MakeAvailable(gsv_openjtalk)
        set(GSV_OPENJTALK_SOURCE "${gsv_openjtalk_SOURCE_DIR}/lib/open_jtalk/src")
    else ()
        # The upstream CMake writes mecab/src/config.h beside its sources.
        # Give each build tree its own copy so CPU and CUDA can configure in parallel.
        file(COPY "${GSV_OPENJTALK_SOURCE}/" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk_sources"
            PATTERN "config.h" EXCLUDE)
        set(GSV_OPENJTALK_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk_sources")
        add_subdirectory("${GSV_OPENJTALK_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/open_jtalk" EXCLUDE_FROM_ALL)
    endif ()
    set_target_properties(openjtalk PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(openjtalk PRIVATE NOMINMAX)
    target_compile_options(openjtalk PRIVATE /wd4267 /wd4244 /wd4305)
    message(STATUS "openjtalk: 从源码构建（${GSV_OPENJTALK_SOURCE}）")
endif ()

# 把 Open JTalk 挂到某个 gsv_frontend 变体（CPU 版和 CUDA 版共用同一个静态库）
function(gsv_attach_openjtalk target)
    if (NOT GSV_OPENJTALK_PREBUILT)
        foreach (module jpcommon mecab/src mecab2njd njd njd2jpcommon njd_set_accent_phrase
                njd_set_accent_type njd_set_digit njd_set_long_vowel njd_set_pronunciation
                njd_set_unvoiced_vowel text2mecab)
            target_include_directories(${target} PRIVATE "${GSV_OPENJTALK_SOURCE}/${module}")
        endforeach ()
    endif ()
    target_link_libraries(${target} PUBLIC openjtalk)
endfunction()
