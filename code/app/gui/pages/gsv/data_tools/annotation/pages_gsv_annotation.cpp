import std;
import mkui;
import gsv;
import voc.gui.annotation_window;
import voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;

namespace voc::ui {
using Mk::ui::operator""_id;

using namespace Mk::wg2;

void GsvAnnotationPanel::load_defaults() {
    auto& app = prefs_;
    output_ = path_join(path_join(app.cfg.output_dir, "gsv"), "annotation");
}

void GsvAnnotationPanel::connect(DialogService& dialogs) {
    ready_ = ui.events().on<WorkspaceReady>([this](const auto&) { load_defaults(); });
    auto& form = ui["annotationScroll"_id]["annotationForm"_id];
    auto& title = form["title"_id];
    title.title = gsv_caption("标注校对", "语音文本校对标注工具");
    title.subtitle = gsv_caption("试听、编辑文本、拆分或合并音频后保存新清单。");
    auto& input = form["input"_id];
    input.label = gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)");
    input.openLabel = gsv_caption("用识别");
    input.valueFn = [this] { return input_; };
    input.onOpen = [this] { manual_input_ = false; };
    input.onBrowse = [this, &dialogs] {
        dialogs.pick_file([this](const std::string& value) {
            if (value.empty()) return;
            manual_input_ = true;
            input_ = value;
        }, gsv_caption("选择标注清单"), {{gsv_caption("标注清单"), "*.list;*.jsonl"}});
    };
    auto& output = form["output"_id];
    output.label = gsv_caption("新清单输出目录", "输出文件夹路径");
    output.valueFn = [this] { return output_; };
    output.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, output_); };
    output.onBrowse = [this, &dialogs] {
        dialogs.pick_folder([this](const std::string& value) { if (!value.empty()) output_ = value; }, gsv_caption("选择标注输出目录"));
    };
    form["edit"_id].onClick([this] { open_editor(false); });
    form["writeBack"_id].onClick([this] { write_back_.open = true; });
    auto& saved = form["saved"_id];
    saved.label = gsv_caption("已保存的清单");
    saved.valueFn = [this] { return saved_; };
    saved.showBrowse = false;
    saved.onOpen = [this] { open_path(prefs_.log, prefs_.feedback, path_parent(saved_)); };
}

void GsvAnnotationPanel::open_review(const std::string& manifest) {
    if (editor_.busy() || manifest.empty()) return;
    manual_input_ = true;
    input_ = manifest;
    saved_.clear();
    open_editor(false);
}

void GsvAnnotationPanel::open_editor(bool in_place) {
    if (editor_.busy()) return;
    editor_input_ = input_;
    editor_output_ = output_;
    editor_project_ = prefs_.cfg.gsv_root;
    try {
        editor_.open(input_, output_, in_place);
        status_ = gsv_caption("正在校对标注");
    } catch (const std::exception& error) {
        status_ = error.what();
    }
}

void GsvAnnotationPanel::poll(const std::string& asr_manifest) {
    if (!manual_input_ && input_ != asr_manifest) {
        input_ = asr_manifest;
        saved_.clear();
    }
    if (editor_project_ != prefs_.cfg.gsv_root || editor_input_ != input_ || editor_output_ != output_)
        saved_.clear();
}

void GsvAnnotationPanel::poll_editor() {
    if (!editor_.busy()) return;
    try {
        auto result = editor_.poll();
        if (!result) return;
        status_.clear();
        if (editor_project_ != prefs_.cfg.gsv_root || editor_input_ != input_ || editor_output_ != output_) return;
        if (!result->empty()) {
            saved_ = std::move(*result);
            status_ = gsv_caption("已保存标注");
        } else {
            status_ = gsv_caption("已关闭校对窗口");
        }
    } catch (const std::exception& error) {
        status_ = error.what();
        prefs_.feedback.toast(status_);
    }
}

void GsvAnnotationPanel::refresh(const Rect& rect, const std::string& asr_manifest) {
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["annotationScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll["annotationForm"_id];
    form.spacing = fs * 0.55f;
    auto& input = form["input"_id];
    input.showOpen = !asr_manifest.empty() && manual_input_;
    setEnabled(input, !editor_.busy());
    setEnabled(form["output"_id], !editor_.busy());
    setEnabled(form["edit"_id], !editor_.busy() && !input_.empty() && !output_.empty());
    setEnabled(form["writeBack"_id], !editor_.busy() && !input_.empty());
    form["status"_id].text = status_;
    setVisible(form["saved"_id], !saved_.empty());
    apply_button_style(form["edit"_id], style_primary(pal(), fs), fs);
    apply_button_style(form["writeBack"_id], style_secondary(pal(), fs), fs);
    if (draw_annotation_dialog(write_back_, true) == AnnotationPrompt::Choice::Accept) open_editor(true);
}

} // namespace voc::ui
