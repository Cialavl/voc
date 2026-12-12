export module voc.models.funasr.common.gguf_files;
import std;

export extern "C++" {

namespace voc::vocsp::funasr_files {

inline constexpr wchar_t kVad[] = L"fsmn-vad.gguf";
inline constexpr wchar_t kParaformer[] = L"paraformer-q8.gguf";
inline constexpr wchar_t kEncoder[] = L"funasr-encoder-f16.gguf";
inline constexpr wchar_t kLlm[] = L"qwen3-0.6b-q4km.gguf";

} // namespace voc::vocsp::funasr_files

}
