// test_audio.cpp —— WAV I/O、重采样、48 Hz 高通的验证。
//
// 参考张量：
//   input_16k          [51200] float32   合成输入
//   hp_16k             [51200] float32   scipy filtfilt(butter(5,48,'high',fs=16000)) 结果

#include "rvc/core/audio.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <filesystem>

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("[audio] start\n");
    auto refs = rvc::test::load_refs();
    std::printf("[audio] refs loaded\n");
    rvc::test::Report report;

    const auto input = refs.at("input_16k");
    std::printf("[audio] input %lld samples\n", static_cast<long long>(input.numel()));
    const auto highpassed = rvc::core::highpass_48hz(input);
    std::printf("[audio] highpass done\n");
    report.check("highpass_48hz", highpassed, refs.at("hp_16k"), 1e-5);

    // WAV 往返：写 16-bit PCM 再读回，误差应只来自量化（≤ 1/32768）
    const auto temp = std::filesystem::temp_directory_path() / "rvc_cpp_audio_roundtrip.wav";
    auto save = rvc::core::save_wav_pcm16(temp, input, 16000);
    if (!save) {
        std::printf("[FAIL] save_wav_pcm16: %s\n", save.error().c_str());
        return 1;
    }
    auto loaded = rvc::core::load_wav(temp);
    if (!loaded) {
        std::printf("[FAIL] load_wav: %s\n", loaded.error().c_str());
        return 1;
    }
    if (loaded->sample_rate != 16000 || loaded->samples.numel() != input.numel()) {
        std::printf("[FAIL] wav roundtrip metadata: sr=%d n=%lld\n", loaded->sample_rate,
                    static_cast<long long>(loaded->samples.numel()));
        return 1;
    }
    report.check("wav_roundtrip", loaded->samples, input, 1.1 / 32767.0);

    // 重采样：16k → 48k → 16k，长信号两端截断后应与原信号接近（sinc 振铃容差）
    auto up = rvc::core::resample({16000, input}, 48000);
    if (!up) {
        std::printf("[FAIL] resample up: %s\n", up.error().c_str());
        return 1;
    }
    auto down = rvc::core::resample(*up, 16000);
    if (!down) {
        std::printf("[FAIL] resample down: %s\n", down.error().c_str());
        return 1;
    }
    const int64_t guard = 512;
    report.check("resample_roundtrip",
                 down->samples.slice(0, guard, down->samples.numel() - guard),
                 input.slice(0, guard, input.numel() - guard), 1e-2);

    std::filesystem::remove(temp);
    std::printf("[audio] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
