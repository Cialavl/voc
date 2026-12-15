import std;
import voc.audio.codec;

namespace {
void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}
double rms(std::span<const float> values) {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (float value : values) sum += static_cast<double>(value) * value;
    return std::sqrt(sum / static_cast<double>(values.size()));
}
std::vector<float> tone(int rate, int milliseconds, double hz) {
    constexpr double pi = 3.14159265358979323846;
    const std::size_t count = static_cast<std::size_t>(rate) * static_cast<std::size_t>(milliseconds) / 1000;
    std::vector<float> samples(count);
    for (std::size_t i = 0; i < count; ++i)
        samples[i] = static_cast<float>(0.5 * std::sin(2.0 * pi * hz * static_cast<double>(i) / rate));
    return samples;
}
void check_high_tone_is_filtered() {
    auto input = tone(48000, 250, 12000.0);
    const double before = rms(input);
    voc::vocsp::AudioBuffer buffer{48000, input};
    voc::vocsp::resample_sinc(buffer, 16000);
    require(buffer.sample_rate == 16000, "sample rate not updated");
    require(buffer.mono.size() >= 3990 && buffer.mono.size() <= 4000, "unexpected resampled length");
    const double after = rms(buffer.mono);
    require(before > 0.3 && after < before * 0.15,
            std::format("12 kHz image was not attenuated: before={} after={}", before, after));
    for (float value : buffer.mono) require(std::isfinite(value), "non-finite resampled sample");
}
void check_passband_is_preserved() {
    auto input = tone(48000, 250, 1000.0);
    const double before = rms(input);
    voc::vocsp::AudioBuffer buffer{48000, input};
    voc::vocsp::resample_sinc(buffer, 16000);
    const double after = rms(buffer.mono);
    require(after > before * 0.80 && after < before * 1.15,
            std::format("1 kHz passband changed unexpectedly: before={} after={}", before, after));
}
void check_decode_audio_wav_downsample() {
    namespace fs = std::filesystem;
    const auto file = fs::temp_directory_path() /
        ("voc-audio-check-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav");
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code error; fs::remove(path, error); } } cleanup{file};
    const auto input = tone(48000, 200, 12000.0);
    const auto path = [](const fs::path& value) {
        const auto text = value.u8string();
        return std::string(reinterpret_cast<const char*>(text.data()), text.size());
    };
    voc::vocsp::write_wav(path(file), input, 48000);
    auto decoded = voc::vocsp::decode_audio(path(file), 16000);
    require(decoded.sample_rate == 16000 && !decoded.empty(), "WAV decode target rate wrong");
    require(rms(decoded.mono) < rms(input) * 0.15, "decode_audio WAV path still aliases high tone");
}
}

int main() {
    try {
        check_high_tone_is_filtered();
        check_passband_is_preserved();
        bool rejected = false;
        try {
            voc::vocsp::AudioBuffer invalid{48000, {0.0F, 0.1F}};
            voc::vocsp::resample_sinc(invalid, 0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "non-positive target rate was not rejected");
        for (int invalid_rate : {0, -1}) {
            bool rejected_decode = false;
            try {
                (void)voc::vocsp::decode_audio("unused.wav", invalid_rate);
            } catch (const std::invalid_argument&) {
                rejected_decode = true;
            }
            require(rejected_decode, "decode_audio accepted a non-positive target rate");
        }
        check_decode_audio_wav_downsample();
        std::println("backend.audio resampling checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.audio failed: {}", error.what());
        return 1;
    }
}
