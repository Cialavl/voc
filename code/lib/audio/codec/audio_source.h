#pragma once
// 音频来源：wav 走自带解码，其它容器（mp4/mkv/m4a/mp3…）走 Windows Media Foundation，
// 不依赖外部 ffmpeg.exe。输出统一 24 kHz 单声道 float。
#include "lib/audio/codec/wav_io.h"

#include <string>

namespace voc::vocsp {

AudioBuffer decode_audio(const std::string& utf8_path, int target_rate = 24000);

} // namespace voc::vocsp
