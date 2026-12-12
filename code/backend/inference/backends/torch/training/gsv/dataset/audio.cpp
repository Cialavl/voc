module;
#include <torch/types.h>

module voc.compute.gsv.audio;
import std;
import gsv;
import gsv.core;
import gsv.pipeline.api;
import rvc.io;

namespace voc::compute {
std::vector<float> decode_mono(const std::filesystem::path& path, int rate) {
    const auto resampled = gsv::pipeline::load_decoder_mono(path, rate);
    if (!resampled.numel()) return {};
    const auto* data = resampled.data_ptr<float>();
    return {data, data + resampled.numel()};
}

std::vector<float> resample_mono(std::span<const float> samples, int source_rate, int rate) {
    // from_blob borrows this read-only span until the synchronous resampler returns.
    const auto input = torch::from_blob(const_cast<float*>(samples.data()),
        {1, static_cast<std::int64_t>(samples.size())}, torch::kFloat32);
    const auto resampled = gsv::pipeline::resample_torchaudio(input, source_rate, rate).contiguous();
    const auto* data = resampled.data_ptr<float>();
    return {data, data + resampled.numel()};
}

void encode_annotation(const std::filesystem::path& source, const std::filesystem::path& draft, std::string_view extension) {
    const auto format = rvc::io::parse_audio_format(extension);
    if (!format) throw std::invalid_argument(gsv::i18n::gsv_caption("原路径写回支持 WAV、FLAC、MP3 和 M4A"));
    auto audio = gsv::core::decode_audio(source);
    const auto samples = torch::from_blob(audio.samples.data(),
        {static_cast<std::int64_t>(audio.samples.size())}, torch::kFloat32);
    const auto result = rvc::io::write_audio_file(draft, samples, audio.sample_rate, {.format = *format});
    if (!result) throw std::runtime_error(result.error());
}
}
