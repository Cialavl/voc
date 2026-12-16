export module voc.gui.platform;
import std;
import mkui;

export extern "C++" {

namespace voc::ui {

class DialogService {
    using Dialog = Mk::wg2::FileDialog;
    Dialog dialog_;
    std::function<void(Dialog::Result)> selected_;

public:
    void watch(Mk::WindowCore& window, std::function<void(std::string)> failed);
    bool busy() const { return static_cast<bool>(selected_); }

    void pick_folder(std::function<void(const std::string&)> cb, const char* title = "选择文件夹") {
        if (busy()) return;
        selected_ = [cb = std::move(cb)](Dialog::Result r) { cb(r.path); };
        dialog_.pickFolder(title ? title : "选择文件夹");
    }

    void pick_file(std::function<void(const std::string&)> cb, const char* title,
                   std::vector<Dialog::Filter> filters = {}) {
        if (busy()) return;
        selected_ = [cb = std::move(cb)](Dialog::Result r) { cb(r.path); };
        dialog_.open(title ? title : "打开文件", std::move(filters));
    }

    void pick_text_file(std::function<void(const std::string&)> cb, const char* title = "打开台词文件") {
        pick_file(std::move(cb), title, {{"文本文件", "*.txt;*.md"}, {"所有文件", "*.*"}});
    }

    void pick_executable(std::function<void(const std::string&)> cb, const char* title = "选择引擎程序") {
        pick_file(std::move(cb), title, {{"可执行文件", "*.exe"}, {"所有文件", "*.*"}});
    }

    void pick_files(std::function<void(std::vector<std::string>)> cb, const char* title,
                    std::vector<Dialog::Filter> filters) {
        if (busy()) return;
        selected_ = [cb = std::move(cb)](Dialog::Result r) { cb(std::move(r.paths)); };
        dialog_.openMultiple(title ? title : "选择多个文件", std::move(filters));
    }
};

} // namespace voc::ui

// 原生窗口外观（Windows 标题栏 / 边框跟随应用主题）
namespace voc::ui {
class WindowAppearance {
public:
    WindowAppearance() = default;
    ~WindowAppearance();
    WindowAppearance(const WindowAppearance&) = delete;
    WindowAppearance& operator=(const WindowAppearance&) = delete;
    void bind(std::uintptr_t handle);
    void apply_theme(bool light_theme) const;
    bool has_pointer() const;

private:
    std::uintptr_t handle_{};
    std::uintptr_t icon_{};
    void apply_icon();
};

void configure_locale_font(Mk::WindowCore& window);
void report_window_error();
} // namespace voc::ui

}
