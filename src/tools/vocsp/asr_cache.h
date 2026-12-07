#pragma once
// ASR 结果缓存：同一份音频（按内容 hash）+ 同一模型 + 同一语言 → 复用 token 时间戳。
// 调参时不必反复跑 whisper（507 秒音频每次约 2 分钟）。
#include "tools/vocsp/asr_whisper.h"

#include <string>
#include <vector>

namespace voc::vocsp {

std::string asr_cache_key(const std::vector<float>& mono_16k, const std::string& model_path,
                          const std::string& language);

bool load_asr_cache(const std::string& cache_dir, const std::string& key, AsrResult& out);
bool save_asr_cache(const std::string& cache_dir, const std::string& key, const AsrResult& result);

} // namespace voc::vocsp
