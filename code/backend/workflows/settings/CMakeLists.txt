voc_library(voc_settings config.cpp)
target_link_libraries(voc_settings PUBLIC voc_foundation)
target_sources(voc_settings PUBLIC FILE_SET CXX_MODULES FILES config.ixx)
