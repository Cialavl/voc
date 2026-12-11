export module voc.audio.playback.preview;
import std;
export import voc.audio.buffer.audio_clip;

export extern "C++" {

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

}
