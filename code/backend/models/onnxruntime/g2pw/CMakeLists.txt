voc_device_library(voc_g2pw_device
    SOURCES g2pw.cpp
    LIBRARIES voc_g2pw_modules voc_gsv_frontend_types voc_onnxruntime_cpu
    DEFINITIONS VOC_G2PW_PREFER_DML=1)
add_library(voc_g2pw_model INTERFACE)
target_link_libraries(voc_g2pw_model INTERFACE voc_g2pw_modules voc_g2pw_device)
