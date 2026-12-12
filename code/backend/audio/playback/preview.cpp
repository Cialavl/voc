#include <windows.h>
import std;
import voc.audio.codec;
import voc.audio.wav;
import voc.audio.playback.preview;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::audio {
PreviewFile::~PreviewFile() {
    if (!path.empty())
        DeleteFileW(to_path(path).c_str());
}

namespace {
std::shared_ptr<PreviewFile> make_preview_file() {
    wchar_t temp[MAX_PATH]{}, name[MAX_PATH]{};
    const auto size = GetTempPathW(MAX_PATH, temp);
    if (!size || size >= MAX_PATH || !GetTempFileNameW(temp, L"voc", 0, name))
        return {};
    auto file = std::make_shared<PreviewFile>();
    file->path = wide_to_utf8(name);
    return file;
}
} // namespace

std::shared_ptr<PreviewFile> render_preview(std::span<const float> samples, int rate, double speed,
                                            std::stop_token stop, double &seconds) {
    if (samples.empty() || rate <= 0 || stop.stop_requested())
        return {};
    speed = std::clamp(speed, 0.25, 4.0);
    std::vector<float> output(std::max<std::size_t>(1, static_cast<std::size_t>(samples.size() / speed)));
    for (std::size_t i = 0; i < output.size(); ++i) {
        if (i % 4096 == 0 && stop.stop_requested())
            return {};
        const double position = i * speed;
        const auto left = std::min(samples.size() - 1, static_cast<std::size_t>(position));
        const auto right = std::min(samples.size() - 1, left + 1);
        const auto fraction = static_cast<float>(position - left);
        output[i] = samples[left] * (1.f - fraction) + samples[right] * fraction;
    }
    auto file = make_preview_file();
    if (!file || stop.stop_requested())
        return {};
    vocsp::write_wav(file->path, output, rate);
    seconds = static_cast<double>(output.size()) / rate;
    return file;
}

Preview read_preview(const std::string &path, std::stop_token stop) {
    Preview result;
    result.source = path;
    if (path.empty() || stop.stop_requested())
        return result;
    if (is_wav_path(to_path(path))) {
        if (!result.clip.load(path))
            throw std::runtime_error("WAV 解码失败：" + path);
    } else {
        auto decoded = vocsp::decode_audio(path, 24000);
        if (decoded.empty() || stop.stop_requested())
            return result;
        result.clip.sample_rate = decoded.sample_rate;
        result.clip.samples = std::move(decoded.mono);
        result.file = make_preview_file();
        if (result.file)
            vocsp::write_wav(result.file->path, result.clip.samples, decoded.sample_rate);
    }
    if (result.clip.valid() && !stop.stop_requested())
        result.peaks = compute_peaks(result.clip.samples, 240);
    return result;
}
} // namespace voc::audio
