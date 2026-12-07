include(FetchContent)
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
target_sources(gsv_frontend PRIVATE ${GSV_FASTTEXT_SOURCES})
target_include_directories(gsv_frontend PRIVATE "${GSV_FASTTEXT_SOURCE}/src")
