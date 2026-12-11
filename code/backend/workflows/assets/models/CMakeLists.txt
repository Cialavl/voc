voc_library(voc_model_files asr_download.cpp)
target_sources(voc_model_files PUBLIC FILE_SET CXX_MODULES BASE_DIRS . FILES
    download.ixx)
target_link_libraries(voc_model_files PUBLIC voc_foundation PRIVATE winhttp bcrypt)
