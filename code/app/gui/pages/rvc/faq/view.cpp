module;
#include <cctype>
#include <cstdio>
#include <cstdlib>

// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/inference/models/rvc/common（合并自 rvc_cpp），转换在 DesktopApp::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。
module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
import voc.gui.desktop_state;
import voc.audio.buffer.audio_clip;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.theme;
import voc.gui.rvc.faq;

import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace voc::ui {

using namespace Mk::wg2;

void RvcPage::setup_faq(mk::TextWrapped<mk::Id("rvcFaqText")>& label) {
	auto& a = *app;
	auto faq = read_text_file(path_join(a.cfg.rvc_root, "docs/cn/faq.md"));
	if (faq.empty()) faq = bundled_rvc_faq;
	faq = std::regex_replace(faq, std::regex(R"(<br\s*/?>)"), "");
	faq = std::regex_replace(faq, std::regex(R"((^|\n)##\s+)"), "$1");
	label.text = std::move(faq);
}

} // namespace voc::ui
} // extern "C++"
