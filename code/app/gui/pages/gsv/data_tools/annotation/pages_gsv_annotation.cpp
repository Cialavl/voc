#include <windows.h>
import std;
import mkui;
import voc.gui.desktop_state;
import gsv;
import voc.workflows.workshop.data_job;
import voc.gui.annotation_window;
import voc.gui.pages.gsv.data_tools.annotation.page_gsv_annotation;
import voc.gui.pages.gsv.gsv_i18n;
import voc.gui.platform;
import voc.gui.theme;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {

using namespace Mk::wg2;

GsvAnnotationPanel::GsvAnnotationPanel(DesktopApp& app)
    : app_(app), output_(path_join(path_join(app.cfg.output_dir, "gsv"), "annotation")) {
    auto& form = panel_.child.at<Id("annotationForm")>();
    auto& title = form.at<Id("title")>();
    title.title = gsv_caption("标注校对", "语音文本校对标注工具");
    title.subtitle = gsv_caption("试听、编辑文本、拆分或合并音频后保存新清单。");
    auto& input = form.at<Id("input")>();
    input.label = gsv_caption("输入标注清单", "标注文件路径 (含文件后缀 *.list)");
    input.openLabel = gsv_caption("用识别");
    input.valueFn = [this] { return input_; };
    input.onOpen = [this] { manual_input_ = false; };
    input.onBrowse = [this] {
        dialogs().pick_file([this](const std::string& value) {
            if (value.empty()) return;
            manual_input_ = true;
            input_ = value;
        }, gsv_caption("选择标注清单"), {{gsv_caption("标注清单"), "*.list;*.jsonl"}});
    };
    auto& output = form.at<Id("output")>();
    output.label = gsv_caption("新清单输出目录", "输出文件夹路径");
    output.valueFn = [this] { return output_; };
    output.onOpen = [this] { open_path(app_, output_); };
    output.onBrowse = [this] {
        dialogs().pick_folder([this](const std::string& value) { if (!value.empty()) output_ = value; }, gsv_caption("选择标注输出目录"));
    };
    form.at<Id("edit")>().label = gsv_caption("打开校对窗口");
    form.at<Id("edit")>().onClick = [this] { open_editor(false); };
    form.at<Id("writeBack")>().label = gsv_caption("打开校对窗口并写回原件");
    form.at<Id("writeBack")>().onClick = [this] {
        if (MessageBoxW(GetActiveWindow(), utf8_to_wide(gsv_caption("保存时将覆盖原始清单和编辑过的音频。打开写回模式？")).c_str(),
                        utf8_to_wide(gsv_caption("写回标注")).c_str(), MB_OKCANCEL | MB_ICONQUESTION | MB_DEFBUTTON2) == IDOK) {
            open_editor(true);
        }
    };
    auto& saved = form.at<Id("saved")>();
    saved.label = gsv_caption("已保存的清单");
    saved.valueFn = [this] { return saved_; };
    saved.showBrowse = false;
    saved.onOpen = [this] { open_path(app_, path_parent(saved_)); };
}

void GsvAnnotationPanel::open_review(const std::string& manifest) {
    if (editing_ || manifest.empty()) return;
    manual_input_ = true;
    input_ = manifest;
    saved_.clear();
    open_editor(false);
}

void GsvAnnotationPanel::open_editor(bool in_place) {
    if (editing_) return;
    editor_input_ = input_;
    editor_output_ = output_;
    editor_project_ = app_.cfg.gsv_root;
    editor_.submit([input = input_, output = output_, in_place](std::stop_token stop) {
        return review_annotations(input, output, in_place, stop,
            [stop](auto model, std::size_t start, std::size_t count) {
                show_annotation_window(std::move(model), start, count, stop);
            });
    });
    editing_ = true;
    status_ = gsv_caption("正在校对标注");
}

void GsvAnnotationPanel::poll(const std::string& asr_manifest) {
    if (!manual_input_ && input_ != asr_manifest) {
        input_ = asr_manifest;
        saved_.clear();
    }
    const bool changed = editor_project_ != app_.cfg.gsv_root || editor_input_ != input_ || editor_output_ != output_;
    if (changed) saved_.clear();
    if (!editing_) return;
    auto result = editor_.poll();
    if (!result) return;
    editing_ = false;
    status_.clear();
    if (changed) return;
    try {
        if (result->second) std::rethrow_exception(result->second);
        if (!result->first->empty()) {
            saved_ = std::move(*result->first);
            status_ = gsv_caption("已保存标注");
        } else {
            status_ = gsv_caption("已关闭校对窗口");
        }
    } catch (const std::exception& error) {
        status_ = error.what();
    }
}

void GsvAnnotationPanel::draw(const Rect& rect, const std::string& asr_manifest) {
    const float fs = metrics::fontSize();
    style_card(panel_, fs);
    auto& scroll = panel_.child;
    scroll.height = std::max(0.0f, rect.h - 2.0f * fs);
    scroll.border = false;   // 外层已有 Card，避免卡片里再套一圈边框
    scroll.padding = {fs * 0.6f, fs * 0.4f};
    auto& form = scroll.at<Id("annotationForm")>();
    form.spacing = fs * 0.55f;
    auto& input = form.at<Id("input")>();
    input.showOpen = !asr_manifest.empty() && manual_input_;
    setEnabled(input, !editing_);
    setEnabled(form.at<Id("output")>(), !editing_);
    setEnabled(form.at<Id("edit")>(), !editing_ && !input_.empty() && !output_.empty());
    setEnabled(form.at<Id("writeBack")>(), !editing_ && !input_.empty());
    form.at<Id("status")>().text = status_;
    setVisible(form.at<Id("saved")>(), !saved_.empty());
    layout(panel_, rect);
}

} // namespace voc::ui
