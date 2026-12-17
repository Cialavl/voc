// RVC 变声页：左侧资源/参数，右侧运行状态与日志。
// 引擎在 backend/models/torch/rvc/common（合并自 rvc_cpp），转换在 voc::RvcConversion::start_rvc() 的后台线程里跑。
// 页面只做：路径选择 / 参数滑条 / 按钮事件 / 状态展示。
module voc.gui.pages.rvc.page_rvc;
import std;
import mkui;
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

std::string RvcFaq::faq_text(const std::string& root) {
	auto faq = read_text_file(path_join(root, "docs/cn/faq.md"));
	if (faq.empty()) faq = bundled_rvc_faq;
	faq = std::regex_replace(faq, std::regex(R"(<br\s*/?>)"), "");
	faq = std::regex_replace(faq, std::regex(R"((^|\n)##\s+)"), "$1");
	return faq;
}

void RvcFaq::refresh() {
    if (directory != settings.cfg.rvc_root) {
        directory = settings.cfg.rvc_root;
        read->submit([dir = *directory](std::stop_token) { return faq_text(dir); });
    }
    auto& text = ui["rvcFaqScroll"_id]["rvcFaqText"_id];
    if (auto result = read->poll())
        text.text = result->first ? std::move(*result->first) : "无法加载常见问题";
}

} // namespace voc::ui
} // extern "C++"
