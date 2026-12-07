include(FetchContent)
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
foreach (module jpcommon mecab/src mecab2njd njd njd2jpcommon njd_set_accent_phrase
        njd_set_accent_type njd_set_digit njd_set_long_vowel njd_set_pronunciation
        njd_set_unvoiced_vowel text2mecab)
    target_include_directories(gsv_frontend PRIVATE "${GSV_OPENJTALK_SOURCE}/${module}")
endforeach ()
target_link_libraries(gsv_frontend PUBLIC openjtalk)
