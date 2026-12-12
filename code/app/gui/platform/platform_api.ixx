export module voc.gui.platform;
import std;
import mkui;

export extern "C++" {

// 文件对话框服务：Win32 IFileDialog 的异步封装（mkui 自带），全局一份，
// 结果回投到调用方登记的回调；窗口在 run() 前注册一次轮询。

namespace voc::ui {

struct DialogService {
	Mk::wg2::FileDialog folder;
	Mk::wg2::FileDialog file_;

	std::function<void(const std::string&)> on_folder;
	std::function<void(const std::string&)> on_file;

	void pick_folder(std::function<void(const std::string&)> cb, const char* title = "选择文件夹") {
		if (busy()) return;
		on_folder = std::move(cb);
		folder.pickFolder(title ? title : "选择文件夹");
	}

	void pick_file(std::function<void(const std::string&)> cb, const char* title,
		std::vector<Mk::wg2::FileDialog::Filter> filters = {}) {
		if (busy()) return;
		on_file = std::move(cb);
		file_.open(title ? title : "打开文件", std::move(filters));
	}

	void pick_text_file(std::function<void(const std::string&)> cb, const char* title = "打开台词文件") {
		pick_file(std::move(cb), title, {{"文本文件", "*.txt;*.md"}, {"所有文件", "*.*"}});
	}

	void pick_executable(std::function<void(const std::string&)> cb, const char* title = "选择引擎程序") {
		pick_file(std::move(cb), title, {{"可执行文件", "*.exe"}, {"所有文件", "*.*"}});
	}

	void pick_files(std::function<void(std::vector<std::string>)> cb, const char* title,
		std::vector<Mk::wg2::FileDialog::Filter> filters);
	void poll_files();
	bool busy() const { return folder.busy() || file_.busy() || multi_result_.valid(); }

private:
	std::function<void(std::vector<std::string>)> on_files_;
	std::future<std::vector<std::string>> multi_result_;
};

DialogService& dialogs();

} // namespace voc::ui

// 原生窗口外观（Windows 标题栏 / 边框跟随应用主题）
namespace voc::ui {
void set_native_window(std::uintptr_t handle);   // MKUI 的 Win32 原生窗口句柄
bool main_window_has_pointer();
void apply_window_icon();
void configure_locale_font(Mk::MainWindow<Mk::window>& window);
void apply_native_window_theme(bool light_theme);
void set_native_window_title(const char* utf8_title);   // 原生标题栏跟随「模块 › 页面」
} // namespace voc::ui

}
