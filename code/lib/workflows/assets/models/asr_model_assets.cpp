#include "lib/workflows/assets/models/asr_model_assets.h"

#include "lib/workflows/assets/models/asr_download.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/inference/models/funasr/fun_asr_nano/asr_funasr.h"
#include "lib/inference/models/funasr/common/gguf_files.h"
#include "lib/inference/models/ct_transformer/punctuation/asr_punctuation.h"
#include "lib/inference/models/funasr/uniasr_yue/asr_uniasr.h"

#include <stdexcept>

namespace voc::vocsp {
namespace {
namespace fs = std::filesystem;
using namespace funasr_files;

constexpr AsrAsset kVadAsset{kVad,
    L"https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF/resolve/main/fsmn-vad.gguf",
    1720512, "1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479"};
constexpr AsrAsset kParaformerAsset{kParaformer,
    L"https://huggingface.co/FunAudioLLM/Paraformer-GGUF/resolve/main/paraformer-q8.gguf",
    236929024, "42bf76ea1575a336aaca4c1b7c01a82b79113e6d04d0d6b799561bfcf07ee011"};
constexpr AsrAsset kEncoderAsset{kEncoder,
    L"https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/funasr-encoder-f16.gguf",
    469331008, "f92f91d01a24fbed6c863495b2ee8c6a6788144a02858b75743f0946668de8a2"};
constexpr AsrAsset kLlmAsset{kLlm,
    L"https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/qwen3-0.6b-q4km.gguf",
    484219776, "cc5057552aa9dddedcda73ea8889854e8a257eb07d0a561b7234465c1e856f22"};

bool prepare_nano_asset(const fs::path& root, AsrAsset asset, std::stop_token stop,bool verify_cached) {
    try {
        return ensure_asr_asset(root, asset, stop, verify_cached);
    } catch (const std::runtime_error&) {
        if (stop.stop_requested()) return false;
        const auto mirror = std::wstring(L"https://modelscope.cn/api/v1/models/FunAudioLLM/Fun-ASR-Nano-GGUF/repo?Revision=master&FilePath=") + asset.filename;
        asset.url = mirror.c_str();
        return ensure_asr_asset(root, asset, stop, verify_cached);
    }
}

constexpr AsrAsset kPunctuation{
    L"model.onnx",
    L"https://modelscope.cn/api/v1/models/csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/repo?Revision=master&FilePath=model.onnx",
    294372519, "e93593a6dbd69a07f8734ef269dbe861a379755f8d1c8354719432116f2c44bd"
};

constexpr AsrAsset kUniAsrAssets[] = {
    {L"model.pt", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=model.pt",
     391745354, "b2693149434bf8e769a8dfc9768f076f01d37ddc577726a132ddf60c967c962b"},
    {L"tokens.json", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=tokens.json",
     28345, "c1ffb67d9155e48fef4bfbab6de65dea04501439c5e340ceaff5ec00002d92d6"},
    {L"am.mvn", L"https://modelscope.cn/api/v1/models/iic/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online/repo?Revision=master&FilePath=am.mvn",
     11246, "5bd22ba016d01e62223e11b9eb8d8ad4482d93f93e9425185271b8418a51dd58"},
};

} // namespace

bool prepare_funasr_assets(const std::string& models, const std::string& variant, std::stop_token stop,bool verify_cached) {
    if (!funasr_runtime_available(variant)) {
        throw std::invalid_argument("缺少原生 FunASR 运行文件，请检查程序目录的 funasr 文件夹");
    }
    if (stop.stop_requested()) return false;
    if (models.empty()) throw std::invalid_argument("需要 FunASR 权重目录");
    const auto root = to_path(models);
    if (!ensure_asr_asset(root, kVadAsset, stop, verify_cached)) return false;
    if (variant == "paraformer") return ensure_asr_asset(root, kParaformerAsset, stop, verify_cached);
    return prepare_nano_asset(root, kEncoderAsset, stop, verify_cached) && prepare_nano_asset(root, kLlmAsset, stop, verify_cached);
}

bool prepare_punctuation_assets(const std::filesystem::path& directory, std::stop_token stop) {
    if (!punctuation_runtime_available()) {
        throw std::invalid_argument("程序目录缺少 funasr/punc 中的原生标点运行库");
    }
    try {
        return ensure_asr_asset(directory, kPunctuation, stop, true);
    } catch (const std::runtime_error&) {
        if (stop.stop_requested()) return false;
        auto mirror = kPunctuation;
        mirror.url = L"https://huggingface.co/csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/resolve/main/model.onnx";
        return ensure_asr_asset(directory, mirror, stop, true);
    }
}

bool prepare_uniasr_assets(const fs::path& models, std::stop_token stop) {
    if (!uniasr_supported()) throw std::runtime_error("此构建未启用原生 UniASR");
    for (const auto& asset : kUniAsrAssets) if (!ensure_asr_asset(models, asset, stop, true)) return false;
    return true;
}

} // namespace voc::vocsp
