voc_library(voc_torch_cpu
    lib/inference/models/funasr/uniasr_yue/asr_uniasr.cpp
    lib/inference/models/silero_vad/vad.cpp
    lib/inference/models/wav2vec2/zh_ctc/wav2vec2.cpp)
target_link_libraries(voc_torch_cpu PUBLIC tvlib gsv_engine voc_audio PRIVATE voc_torch)
target_compile_options(voc_torch_cpu PRIVATE /wd4267 /wd4244 /wd4305 /wd4309)
if (TARGET rvc::engine)
    target_link_libraries(voc_torch_cpu PUBLIC rvc::engine)
    target_compile_definitions(voc_torch_cpu PRIVATE VOCSP_WITH_UNIASR)
endif ()
