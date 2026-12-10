#pragma once
#include "lib/audio/buffer/audio_clip.h"
#include <memory>
#include <stop_token>
#include <span>

namespace voc::audio {
struct PreviewFile {
    std::string path;
    ~PreviewFile();
};
struct Preview {
    std::string source;
    AudioClip clip;
    Peaks peaks;
    std::shared_ptr<PreviewFile> file;
};
std::shared_ptr<PreviewFile> render_preview(std::span<const float> samples, int rate, double speed,
    std::stop_token stop, double& seconds);
Preview read_preview(const std::string& path, std::stop_token stop);
}
