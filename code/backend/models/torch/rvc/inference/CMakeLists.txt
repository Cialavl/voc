voc_library(voc_rvc_torch_backend
    offline_backend.cpp
    realtime_backend.cpp
    model_tools_backend.cpp)
target_link_libraries(voc_rvc_torch_backend PUBLIC voc_rvc_runtime_api
    PRIVATE voc_torch rvc::engine voc_foundation)
