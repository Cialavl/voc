add_library(voc_uniasr_model STATIC uniasr_yue/asr_uniasr.cpp)
voc_configure_msvc(voc_uniasr_model)
target_sources(voc_uniasr_model PUBLIC FILE_SET CXX_MODULES FILES uniasr_yue/asr_uniasr.ixx)
if (TARGET rvc::engine)
    target_compile_definitions(voc_uniasr_model PRIVATE VOCSP_WITH_UNIASR)
    target_include_directories(voc_uniasr_model SYSTEM PRIVATE "${CPP_LIBS_ROOT}/Boost/include/boost-1_91")
    target_link_libraries(voc_uniasr_model PRIVATE voc_torch rvc::engine)
endif ()

target_link_libraries(voc_uniasr_model
    PRIVATE rvc_modules)
