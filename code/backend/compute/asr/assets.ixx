export module voc.compute.asr.assets;
import std;

// 纯项目 ASR 资产文件命名契约：资产准备（workflows/assets）与推理模型共用同一口径，
// 不让工作流依赖 models 目录的模块。
export namespace voc::compute::asr::assets {

inline constexpr wchar_t kVad[] = L"fsmn-vad.gguf";
inline constexpr wchar_t kParaformer[] = L"paraformer-q8.gguf";
inline constexpr wchar_t kEncoder[] = L"funasr-encoder-f16.gguf";
inline constexpr wchar_t kLlm[] = L"qwen3-0.6b-q4km.gguf";

} // namespace voc::compute::asr::assets
