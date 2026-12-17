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

void GsvAnnotationPanel::default_manifest(std::function<std::string()> source) {
    ui.find("input"_id).defaultPath = std::move(source);
}

void GsvAnnotationPanel::connect(DialogService& dialogs) {
    auto& form = ui["annotationScroll"_id]["annotationForm"_id];
    field_ui::heading(form["title"_id], gsv_caption("标注校对", "语音文本校对标注工具"), gsv_caption("试听、编辑文本、拆分或合并音频后保存新清单。"));
    auto& input = form["input"_id];
    input.file(dialogs, gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)"), "*.list;*.jsonl");
    field_ui::reset(input).label = gsv_caption("用识别");
    auto& output = form["output"_id];
    output.folder(dialogs, prefs_.log, prefs_.feedback, gsv_caption("新清单输出目录", "输出文件夹路径"));
    output.defaultPath = [this] { return path_join(prefs_.cfg.output_dir, "gsv/annotation"); };
    form["edit"_id].onClick([this] { open_editor(false); });
    form["writeBack"_id].onClick([this] { write_back_.open = true; });
    auto& saved = form["saved"_id];
    field_ui::configure(saved, gsv_caption("已保存的清单"));
    field_ui::open(saved).onClick = [this] { open_path(prefs_.log, prefs_.feedback, path_parent(saved_manifest())); };
}

const std::string& GsvAnnotationPanel::saved_manifest() const {
    return field_ui::value(ui.find("saved"_id)).text.get();
}

void GsvAnnotationPanel::open_review(const std::string& manifest) {
    if (editor_.busy() || manifest.empty()) return;
    ui["annotationScroll"_id]["annotationForm"_id]["input"_id].override_path = manifest;
    field_ui::value(ui.find("saved"_id)).text.clear();
    open_editor(false);
}

void GsvAnnotationPanel::open_editor(bool in_place) {
    if (editor_.busy()) return;
    if (!same_document()) field_ui::value(ui.find("saved"_id)).text.clear();
    editor_input_ = input_manifest();
    editor_output_ = ui["annotationScroll"_id]["annotationForm"_id]["output"_id].path();
    editor_project_ = prefs_.cfg.gsv_root;
    auto& status = ui.find("status"_id).text;
    try {
        editor_.open(editor_input_, editor_output_, in_place);
        status = gsv_caption("正在校对标注");
    } catch (const std::exception& error) {
        status = error.what();
    }
}

std::string GsvAnnotationPanel::input_manifest() const {
    return ui["annotationScroll"_id]["annotationForm"_id]["input"_id].path();
}

bool GsvAnnotationPanel::same_document() const {
    const auto& output = ui["annotationScroll"_id]["annotationForm"_id]["output"_id];
    return editor_project_ == prefs_.cfg.gsv_root && editor_input_ == input_manifest() && editor_output_ == output.path();
}

void GsvAnnotationPanel::poll_editor() {
    auto& saved = field_ui::value(ui.find("saved"_id)).text;
    auto& status = ui.find("status"_id).text;
    if (!saved.empty() && !same_document()) {
        saved.clear();
        status.clear();
    }
    if (!editor_.busy()) return;
    try {
        auto result = editor_.poll();
        if (!result) return;
        status.clear();
        if (!same_document()) return;
        if (!result->empty()) {
            saved = std::move(*result);
            status = gsv_caption("已保存标注");
        } else {
            status = gsv_caption("已关闭校对窗口");
        }
    } catch (const std::exception& error) {
        status = error.what();
        prefs_.feedback.toast(status.get());
    }
}

void GsvAnnotationPanel::refresh(const Rect& rect) {
    const float fs = metrics::fontSize();
    style_card(ui.root(), fs);
    auto& scroll = ui["annotationScroll"_id];
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll["annotationForm"_id];
    form.spacing = fs * 0.55f;
    auto& input = form["input"_id];
    const bool can_edit = !editor_.busy() && !input.path().empty();
    setEnabled(form.at<mk::Id("input")>(), !editor_.busy());
    setEnabled(form.at<mk::Id("output")>(), !editor_.busy());
    setEnabled(form["edit"_id], can_edit && !form["output"_id].path().empty());
    setEnabled(form["writeBack"_id], can_edit);
    setVisible(form["saved"_id], !saved_manifest().empty());
    mk::setStyle(form["edit"_id], style_primary(pal(), fs));
    mk::setStyle(form["writeBack"_id], style_secondary(pal(), fs));
    if (draw_annotation_dialog(write_back_, true) == AnnotationPrompt::Response::Accept) open_editor(true);
}

} // namespace voc::ui
