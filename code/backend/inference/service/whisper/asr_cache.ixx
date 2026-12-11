export module voc.inference.service.whisper.asr_cache;
import std;

export extern "C++" {

// 同一份音频、模型文件版本、推理后端和解码配置可复用 token 时间戳。

namespace voc::whisper { struct AsrResult; struct WhisperDecodeOptions; }

namespace voc::vocsp {

std::string asr_cache_key(const std::vector<float>& mono_16k, const std::string& model_path,
                          std::string_view language, std::string_view backend,
                          const whisper::WhisperDecodeOptions& options);

bool load_asr_cache(const std::string& cache_dir, const std::string& key, whisper::AsrResult& out);
bool save_asr_cache(const std::string& cache_dir, const std::string& key, const whisper::AsrResult& result);

} // namespace voc::vocsp

}
