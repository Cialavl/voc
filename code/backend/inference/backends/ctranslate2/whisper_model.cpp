module;

#include <torch/types.h>
#include <torch/csrc/autograd/InferenceMode.h>

#include <cmath>

module voc.models.whisper.ctranslate2;
import std;

extern "C++" {
namespace voc::whisper::ct2 {
namespace {

constexpr int kFft = 400;
constexpr int kHop = 160;
constexpr int kSamples = kHop * segment_frames;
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
            const double f = bin * (sample_rate / kFft);
            const double left = (f - hz[band]) / (hz[band + 1] - hz[band]);
            const double right = (hz[band + 2] - f) / (hz[band + 2] - hz[band + 1]);
            w[band][bin] = static_cast<float>(std::max(0.0, std::min(left, right)) * scale);
        }
    }
    return weights;
}

} // namespace

void validate_model_directory(const std::filesystem::path& folder) {
    if (!std::filesystem::is_regular_file(folder / L"model.bin") ||
        !std::filesystem::is_regular_file(folder / L"config.json")) {
        throw std::invalid_argument("CTranslate2 权重目录缺少 model.bin 或 config.json");
    }
}

struct WhisperModel::Impl {
    Decoder decoder;
    torch::Tensor filters;
    torch::Tensor window;
};

WhisperModel::WhisperModel(Decoder decoder)
    : impl_(std::make_unique<Impl>()) {
    const auto bins = decoder.mel_bins;
    if (bins != 80 && bins != 128) throw std::runtime_error("Whisper Mel 通道数必须为 80 或 128");
    impl_->decoder = std::move(decoder);
    impl_->filters = mel_filters(bins);
    impl_->window = torch::hann_window(kFft, torch::kFloat32);
}

WhisperModel::~WhisperModel() = default;

std::string WhisperModel::backend_name() const {
    return "CTranslate2 · " + impl_->decoder.device + " · " + impl_->decoder.precision;
}

bool WhisperModel::is_multilingual() const { return impl_->decoder.multilingual; }
bool WhisperModel::using_cuda() const { return impl_->decoder.device == "cuda"; }

AsrResult WhisperModel::transcribe(std::span<const float> audio, const std::string& language,
                                   const WhisperDecodeOptions& options) const {
    torch::InferenceMode inference;
    AsrResult result{.seconds = static_cast<double>(audio.size()) / sample_rate, .language = language};
    const auto stop = options.stop;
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
        const auto power = stft.narrow(1, 0, segment_frames).abs().square();
        const auto log = torch::matmul(impl_->filters, power).clamp_min(1.0e-10).log10();
        const auto features = ((torch::maximum(log, log.max() - 8.0) + 4.0) / 4.0).contiguous();
        if (stop.stop_requested()) break;
        const bool defer = options.defer_chinese_decode && impl_->decoder.can_defer && result.language == "auto";
        Decoded decoded;
        try {
            decoded = impl_->decoder.forward({features.data_ptr<float>(), static_cast<std::size_t>(features.numel())},
                                             result.language, defer);
            if (decoded.text.size() >= decode_text_capacity) {
                throw std::runtime_error("Whisper output exceeded the text buffer");
            }
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("CTranslate2 解码失败：") + error.what());
        }
        result.language = std::move(decoded.language);
        if (defer && (result.language == "zh" || result.language == "yue")) break;
        result.text += decoded.text;
    }
    return result;
}

} // namespace voc::whisper::ct2
} // extern "C++"
