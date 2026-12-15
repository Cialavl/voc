export module voc.gui.window_capture;
import std;

export namespace voc::ui {

enum class CaptureStatus { pending, saved, failed };

class WindowCapture {
public:
    WindowCapture();
    ~WindowCapture();
    CaptureStatus save(std::uintptr_t window, const std::filesystem::path& path);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace voc::ui
