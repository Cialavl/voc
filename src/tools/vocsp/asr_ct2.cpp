#include "tools/vocsp/asr_ct2.h"

#include "core/fsutil.h"
#include "gpu/voc_ct2_api.h"
#include "tools/vocsp/asr_whisper.h"

#include <windows.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <system_error>

namespace voc::vocsp {
namespace {

constexpr int kRate = 16000;
constexpr int kFft = 400;
constexpr int kHop = 160;
constexpr int kFrames = 3000;
constexpr int kSamples = kHop * kFrames;
constexpr int kFftBins = kFft / 2 + 1;

torch::Tensor mel_filters(int bands) {
    auto weights = torch::empty({bands, kFftBins}, torch::kFloat32);
    auto w = weights.accessor<float, 2>();
    std::vector<double> hz(bands + 2);
    for (int i = 0; i < bands + 2; ++i) {
        const double mel = i * 45.245640471924965 / (bands + 1);
        hz[i] = mel < 15.0 ? mel * (200.0 / 3) : 1000.0 * std::exp(std::log(6.4) / 27.0 * (mel - 15.0));
    }
    for (int band = 0; band < bands; ++band) {
        const double scale = 2.0 / (hz[band + 2] - hz[band]);
        for (int bin = 0; bin < kFftBins; ++bin) {
            const double f = bin * (kRate / kFft);
            const double left = (f - hz[band]) / (hz[band + 1] - hz[band]);
            const double right = (hz[band + 2] - f) / (hz[band + 2] - hz[band + 1]);
            w[band][bin] = static_cast<float>(std::max(0.0, std::min(left, right)) * scale);
        }
    }
    return weights;
}

std::filesystem::path module_path() {
    std::wstring exe(32768, L'\0');
    const auto count = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!count || count >= exe.size()) throw std::runtime_error("无法定位 CTranslate2 模块目录");
    exe.resize(count);
    return std::filesystem::path(exe).parent_path() / L"voc_ct2.dll";
}

} // namespace

struct Ct2Asr::Impl {
#ifndef VOC_CT2_STATIC
    HMODULE dll = nullptr;
#endif
    void* model = nullptr;
    VocCt2Close close = nullptr;
    VocCt2Decode decode = nullptr;
    VocCt2Decode decode_for_routing = nullptr;
    bool multilingual = true;
    VocCt2ModelInfo info{};
    torch::Tensor filters;
    torch::Tensor window;

    ~Impl() {
        if (model) close(model);
#ifndef VOC_CT2_STATIC
        if (dll) FreeLibrary(dll);
#endif
    }
};

Ct2Asr::Ct2Asr(const std::string& folder, const std::string& device, const std::string& precision)
    : impl_(std::make_unique<Impl>()) {
    const auto path = to_path(folder);
    if (!std::filesystem::is_regular_file(path / L"model.bin") ||
        !std::filesystem::is_regular_file(path / L"config.json")) {
        throw std::invalid_argument("CTranslate2 权重目录缺少 model.bin 或 config.json");
    }
    // Set before loading CT2: its GEMM backend is a static initialized on DLL load.
    if (GetEnvironmentVariableW(L"CT2_USE_MKL", nullptr, 0) == 0) {
        _putenv_s("CT2_USE_MKL", "1");
        SetEnvironmentVariableW(L"CT2_USE_MKL", L"1");
    }
#ifdef VOC_CT2_STATIC
    impl_->close = &voc_ct2_close_v1;
    impl_->decode = &voc_ct2_decode_v1;
    impl_->decode_for_routing = &voc_ct2_decode_for_routing_v1;
    char error[1024]{};
    impl_->model = voc_ct2_open_v1(path.c_str(), device.c_str(), precision.c_str(), &impl_->info, error, sizeof(error));
    if (!impl_->model) throw std::runtime_error(std::string("CTranslate2 加载失败：") + error);
    impl_->multilingual = voc_ct2_is_multilingual_v1(impl_->model);
#else
    const auto module = module_path();
    impl_->dll = LoadLibraryExW(module.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!impl_->dll) throw std::system_error(GetLastError(), std::system_category(), "加载 voc_ct2.dll 或其原生依赖");
    const auto open = reinterpret_cast<VocCt2Open>(GetProcAddress(impl_->dll, "voc_ct2_open_v1"));
    impl_->close = reinterpret_cast<VocCt2Close>(GetProcAddress(impl_->dll, "voc_ct2_close_v1"));
    impl_->decode = reinterpret_cast<VocCt2Decode>(GetProcAddress(impl_->dll, "voc_ct2_decode_v1"));
    impl_->decode_for_routing = reinterpret_cast<VocCt2Decode>(GetProcAddress(impl_->dll, "voc_ct2_decode_for_routing_v1"));
    if (!open || !impl_->close || !impl_->decode) throw std::runtime_error("CTranslate2 模块接口版本不匹配");
    char error[1024]{};
    impl_->model = open(path.c_str(), device.c_str(), precision.c_str(), &impl_->info, error, sizeof(error));
    if (!impl_->model) throw std::runtime_error(std::string("CTranslate2 加载失败：") + error);
    if (const auto multilingual = reinterpret_cast<VocCt2IsMultilingual>(GetProcAddress(impl_->dll, "voc_ct2_is_multilingual_v1"))) {
        impl_->multilingual = multilingual(impl_->model);
    }
#endif
    const auto bins = impl_->info.mel_bins;
    if (bins != 80 && bins != 128) throw std::runtime_error("Whisper Mel 通道数必须为 80 或 128");
    impl_->filters = mel_filters(bins);
    impl_->window = torch::hann_window(kFft, torch::kFloat32);
}

Ct2Asr::~Ct2Asr() = default;

std::string Ct2Asr::backend_name() const {
    return std::string("CTranslate2 · ") + impl_->info.device + " · " + impl_->info.precision;
}

bool Ct2Asr::is_multilingual() const { return impl_->multilingual; }

AsrResult Ct2Asr::transcribe(std::span<const float> audio, const std::string& language, std::stop_token stop,
                             bool defer_funasr) const {
    torch::InferenceMode inference;
    AsrResult result{.seconds = static_cast<double>(audio.size()) / kRate, .language = language};
    auto decoded = std::make_unique<std::array<char, 65536>>();
    for (std::size_t offset = 0; offset < audio.size() && !stop.stop_requested(); offset += kSamples) {
        constexpr int half_fft = kFft / 2;
        auto pcm = torch::zeros({kSamples + kFft}, torch::kFloat32);
        auto* samples = pcm.data_ptr<float>();
        const auto begin = offset >= half_fft ? offset - half_fft : 0;
        const auto end = std::min(audio.size(), begin + kSamples + kFft - (offset == 0 ? half_fft : 0));
        std::copy(audio.begin() + begin, audio.begin() + end, samples + (offset == 0 ? half_fft : 0));
        if (offset == 0) {
            for (int i = 1; i <= half_fft && i < audio.size(); ++i) samples[half_fft - i] = audio[i];
        }
        const auto stft = torch::stft(pcm, kFft, kHop, kFft, impl_->window, false, "reflect", false, true, true);
        const auto power = stft.narrow(1, 0, kFrames).abs().square();
        const auto log = torch::matmul(impl_->filters, power).clamp_min(1.0e-10).log10();
        const auto features = ((torch::maximum(log, log.max() - 8.0) + 4.0) / 4.0).contiguous();
        if (stop.stop_requested()) break;
        char actual_language[16]{};
        char error[1024]{};
        const bool defer = defer_funasr && impl_->decode_for_routing && result.language == "auto";
        const auto decode = defer ? impl_->decode_for_routing : impl_->decode;
        if (!decode(impl_->model, features.data_ptr<float>(), result.language.c_str(),
            actual_language, sizeof(actual_language), decoded->data(), decoded->size(), error, sizeof(error))) {
            throw std::runtime_error(std::string("CTranslate2 解码失败：") + error);
        }
        result.language = actual_language;
        if (defer && (result.language == "zh" || result.language == "yue")) break;
        result.text += decoded->data();
    }
    return result;
}

} // namespace voc::vocsp
