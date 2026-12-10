voc_library(voc_funasr_cpu lib/inference/models/funasr/fun_asr_nano/asr_funasr.cpp)
target_link_libraries(voc_funasr_cpu PRIVATE voc_audio)
