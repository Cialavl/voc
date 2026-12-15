export module gsv.training.annotation;
import std;

export extern "C++" {

namespace gsv::train {

struct AnnotationOptions {
    std::filesystem::path input, output, audio_root, audio_out;
    std::size_t page_size = 10;
    bool in_place = false;
};

struct AnnotationWindowModel {
    std::function<std::size_t()> size;
    std::function<std::filesystem::path(std::size_t)> audio;
    std::function<std::filesystem::path(std::size_t)> playback_audio;
    std::function<std::string(std::size_t)> text;
    std::function<void(std::size_t, std::string)> set_text;
    std::function<void(const std::vector<std::size_t>&)> erase;
    std::function<void(std::size_t, double)> split;
    std::function<void(const std::vector<std::size_t>&, double)> merge;
    std::function<void()> save;
    std::function<bool()> unsaved;
};

// The session owns the manifest and pending clips for the duration of the view.
using AnnotationView = std::function<void(AnnotationWindowModel, std::size_t, std::size_t)>;
bool edit_annotations(const AnnotationOptions& options, const AnnotationView& view);

}  // namespace gsv::train

}
