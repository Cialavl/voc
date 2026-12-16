export module voc.audio.playback.preview;
import std;
export import voc.audio.buffer.audio_clip;

export extern "C++" {

namespace voc::audio {
// 每个工作区独立管理一次试听，设备错误在窗口线程取回。
class Playback {
public:
    Playback();
    ~Playback();
    bool start(const std::string& path, float seconds);
    void stop();
    bool active() const;
    float progress() const;
    std::string take_error();

private:
    struct State;
    std::unique_ptr<State> state_;
};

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
