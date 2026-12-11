module voc.gui.application;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;

extern "C++" {
namespace voc::ui {
bool open_path(DesktopApp& app, const std::string& path) {
	std::string error;
	if (Mk::wg2::revealInExplorer(path, &error)) return true;
	const std::string detail = error.empty() ? path : error;
	// 受限环境（沙箱/启动器作业）里系统会拒绝访问资源管理器：把路径放进剪贴板，至少能手动粘贴
	const bool copied = Mk::wg2::setClipboardText(path);
	app.log_ui("打开目录失败：" + path + "（" + detail + "）" + (copied ? "；路径已复制到剪贴板" : ""), 3);
	app.toast(std::string("打开失败") + (copied ? "（路径已复制）" : "") + "：" + detail);
	return false;
}

}
} // extern "C++"
