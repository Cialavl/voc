export module voc.gui.annotation_layout;
import std;
import mkui;
import gsv.core;
import voc.tasks.tasks;
import voc.gui.annotation_playback;
import voc.gui.components;
import voc.gui.pages.gsv.gsv_i18n;

export namespace voc::ui {
using Mk::ui::operator""_id;

inline auto confirmationUI() {
    using namespace Mk::ui;
    return column("panel"_id).margin(0).children(
        label("title"_id, ""),
        textWrapped("description"_id),
        spacer("fill"_id),
        row("choices"_id).margin(0).children(
            button("cancel"_id, gsv_caption("取消")), button("discard"_id, gsv_caption("不保存")),
            button("accept"_id, gsv_caption("保存"))));
}

struct AnnotationPrompt {
    mk::ChromeSlot chromeSlot{};
    enum class Choice { None, Accept, Discard, Cancel };
    decltype(Mk::ui::part(confirmationUI())) root{confirmationUI()};
    AnnotationPrompt();
    bool write_back = false;
    Choice choice = Choice::None;
    mk::Size hint(const mk::Size& space) const { return space; }
    mk::Policy policy() const { return {}; }
    void draw(const mk::Rect&);
};

inline auto annotationDialogUI() {
    using namespace Mk::ui;
    return popupModal("annotationDialog"_id,
        customWidget("annotationPrompt"_id, [] { return AnnotationPrompt{}; }));
}

using AnnotationDialog = decltype(Mk::ui::part(annotationDialogUI()));
AnnotationPrompt::Choice draw_annotation_dialog(AnnotationDialog& dialog, bool write_back);

Rect local_rect(const Rect& r) {
    const auto p = mk::toWindowLocal(tl(r));
    return {p.x, p.y, r.w, r.h};
}

// InputTextMultiline 只提供定长数组。用 MKUI 的动态字符串接收变长编辑，
// 同长度修改由多行控件直接写入原字符串。
bool edit_transcript(const Rect& r, std::string& text, int id) {
    using Buffer = mk::InputTextString<"transcript">;
    struct Edit {
        Buffer buffer;
        bool resized = false;
    } edit;
    mk::placeCursorScreen(r);
    mk::backend::PushID(id);
    const bool changed = mk::backend::InputTextMultiline("##transcript", text.data(), text.size() + 1,
        {r.w, r.h}, mk::inputtextflags::CallbackResize, [](mk::TextEditData* event, void* user) {
            auto& state = *static_cast<Edit*>(user);
            state.resized = event->isResizeEvent();
            return Buffer::resizeCallback(event, &state.buffer);
        }, &edit);
    mk::backend::PopID();
    if (edit.resized) text = edit.buffer.text.get();
    return changed;
}

AnnotationPrompt::AnnotationPrompt() {
    auto& choices = root["choices"_id];
    mk::setStretch(root["fill"_id], 1.f);
    const auto bind = [this](auto& button, Choice result) {
        mk::setStretch(button, 1.f);
        button.onClick([this, result] { choice = result; });
    };
    bind(choices["accept"_id], Choice::Accept);
    bind(choices["discard"_id], Choice::Discard);
    bind(choices["cancel"_id], Choice::Cancel);
}

void AnnotationPrompt::draw(const Rect&) {
    const auto& p = pal();
    const float fs = mk::metrics::fontSize();
    root.spacing = fs * .64f;
    root["title"_id].text = gsv_caption(write_back ? "写回标注" : "保存本次标注更改？");
    root["description"_id].text = gsv_caption(write_back ? "保存时将覆盖原始清单和编辑过的音频。打开写回模式？"
        : "关闭后，未保存的文本和音频编辑将丢失。");
    auto& choices = root["choices"_id];
    style_action_row(choices, fs);
    mk::setVisible(choices["discard"_id], !write_back);
    auto danger = style_secondary(p, fs);
    danger.text = p.danger;
    auto& accept = choices["accept"_id];
    accept.label = gsv_caption(write_back ? "确认写回" : "保存");
    apply_button_style(accept, write_back ? danger : style_primary(p, fs), fs);
    apply_button_style(choices["discard"_id], danger, fs);
    apply_button_style(choices["cancel"_id], style_secondary(p, fs), fs);
    mk::layout(root, local_rect(inset(mk::metrics::screenContentRect(), fs * .65f, fs * .5f)));
    if (mk::backend::IsKeyPressed(mk::Key::Escape)) choice = Choice::Cancel;
    else if (choice != Choice::None) mk::closePopup();
}

AnnotationPrompt::Choice draw_annotation_dialog(AnnotationDialog& dialog, bool write_back) {
    auto& content = dialog["annotationPrompt"_id];
    content.write_back = write_back;
    if (dialog.open) {
        dialog.flags = mk::winflags::NoTitleBar | mk::winflags::NoResize | mk::winflags::NoScrollbar;
        const auto center = mk::mainViewportCenter();
        const float fs = mk::metrics::fontSize();
        const Vec2 size{std::min(fs * 28.f, center.x * 1.92f), std::min(fs * 11.2f, center.y * 1.95f)};
        mk::setNextWindowSize(size);
        mk::setNextWindowPos({center.x - size.x * .5f, center.y - size.y * .5f});
    }
    mk::layout(dialog, {});
    return std::exchange(content.choice, AnnotationPrompt::Choice::None);
}

namespace annotation_ui {
using namespace Mk::ui;

// 只有波形和动态多行输入需要自定义绘制。其余控件由 MKUI 测量和排布。
struct Preview {
    gsv::core::DecodedAudio audio;
    Peaks peaks;
};

struct Wave {
    mk::ChromeSlot chromeSlot{};
    std::optional<Preview> clip;
    annotation::Playback playback;
    std::size_t cursor = 0;
    bool decoding = false, autoplay = false;
    tasks::Latest<Preview> decode;
    float fraction{};
    std::function<void(float)> seek;

    void stop() {
        if (auto pos = playback.position()) cursor = *pos;
        playback.stop();
        autoplay = false;
        if (decoding) decode.cancel();
        decoding = false;
    }

    void load(const std::filesystem::path& path) {
        if (decoding) return;
        decoding = true;
        decode.submit([path](std::stop_token stop) {
            Preview preview;
            if (stop.stop_requested()) return preview;
            preview.audio = gsv::core::decode_audio(path);
            if (preview.audio.samples.empty() || preview.audio.sample_rate <= 0)
                throw std::runtime_error(gsv_caption("此音频没有可用采样"));
            if (!stop.stop_requested()) preview.peaks = compute_peaks(preview.audio.samples, 460);
            return preview;
        });
    }

    void reset() {
        stop();
        clip.reset();
        fraction = 0.f;
        cursor = 0;
    }

    void start() {
        if (cursor >= clip->audio.samples.size()) cursor = 0;
        playback.start(clip->audio, cursor);
    }

    void move_to(float position) {
        playback.stop();
        cursor = static_cast<std::size_t>(std::clamp<double>(position, 0., 1.) * clip->audio.samples.size());
    }

    mk::Size hint(const mk::Size& space) const { return {space.w, mk::metrics::fontSize() * 5.f}; }
    mk::Policy policy() const { return {}; }
    void draw(const Rect& bounds) {
        const auto wave = screen_rect(bounds);
        auto dl = Canvas::window();
        const float fs = mk::metrics::fontSize();
        dl.rectFilled(wave, rgba(pal().panel), fs * .44f);
        if (!clip) {
            text_center(dl, wave, gsv_caption(decoding ? "正在解码试听音频" : "试听后显示时长"),
                rgba(pal().text_dim), fs * .85f);
            return;
        }
        const auto track = inset(wave, fs * .45f, fs * .48f);
        const auto hit = mk::hitTest("##track", wave);
        if (hit.hovered) mk::setCursor(mk::Cursor::Hand);
        if (hit.active) seek((mk::metrics::mousePos().x - track.x) / std::max(1.f, track.w));
        waveform(dl, track, clip->peaks, rgba(pal().accent), fraction);
    }
};

struct Transcript {
    mk::ChromeSlot chromeSlot{};
    std::string* value{};
    int revision{};
    std::function<void()> onChange;
    mk::Size hint(const mk::Size& space) const { return {space.w, mk::metrics::fontSize() * 3.f}; }
    mk::Policy policy() const { return {mk::Policy::Expanding, mk::Policy::Expanding}; }
    void draw(const Rect& bounds) {
        if (value && edit_transcript(screen_rect(bounds), *value, revision)) onChange();
    }
};

struct DialogLayer {
    mk::ChromeSlot chromeSlot{};
    AnnotationDialog prompt{annotationDialogUI()};
    void visitChildren(auto visit) { visit(prompt); }
    std::function<void(AnnotationPrompt::Choice)> onResponse;
    std::function<void()> onSave;
    mk::Size hint(const mk::Size&) const { return {}; }
    mk::Policy policy() const { return {}; }
    void draw(const Rect&) {
        // 在多行输入提交当前帧的文字之后响应保存。
        const auto io = mk::backend::IO();
        if (!prompt.open && !prompt.alive && io.keyCtrl && !io.keyShift && !io.keyAlt &&
            mk::backend::IsKeyPressed(mk::Key::S, false)) onSave();
        onResponse(draw_annotation_dialog(prompt, false));
    }
};

auto listUI() {
    return card("manifest"_id).child(column("items"_id).margin(0).children(
        row("heading"_id).margin(0).children(label("title"_id, gsv_caption("标注清单")),
            spacer("fill"_id), label("range"_id, "")),
        virtualList("rows"_id),
        row("selection"_id).margin(0).children(label("count"_id, ""),
            spacer("fill"_id), button("invert"_id, gsv_caption("反选当前页"))),
        row("paging"_id).margin(0).children(
            button("prev"_id, gsv_caption("上一页")), button("next"_id, gsv_caption("下一页")))));
}

auto editorUI() {
    return card("editor"_id).child(column("detail"_id).margin(0).children(
        ellipsisLabel("filename"_id),
        row("source"_id).margin(0).children(ellipsisLabel("path"_id),
            button("copy"_id, gsv_caption("复制路径"))),
        customWidget("wave"_id, [] { return Wave{}; }), sliderF("seek"_id),
        row("playback"_id).margin(0).children(
            button("play"_id, gsv_caption("播放")), button("stop"_id, gsv_caption("停止")),
            ellipsisLabel("time"_id), button("split"_id, gsv_caption("在当前位置拆分"))),
        row("heading"_id).margin(0).children(label("title"_id, gsv_caption("标注文本")),
            spacer("fill"_id), label("index"_id, "")),
        customWidget("transcript"_id, [] { return Transcript{}; }),
        row("edits"_id).margin(0).children(label("caption"_id, gsv_caption("合并间隔（秒）")),
            inputTextString("gap"_id), button("merge"_id, gsv_caption("合并选中")),
            spacer("fill"_id), button("delete"_id, gsv_caption("删除选中")))));
}

auto layout() {
    return overlay("annotation"_id).margin(0).children(
        column("review"_id).children(
            row("bar"_id).margin(0).children(label("title"_id, gsv_caption("GPT-SoVITS 标注")),
                spacer("fill"_id), label("mode"_id, ""), label("shortcut"_id, "Ctrl + S"),
                button("save"_id, gsv_caption("保存"))),
            row("content"_id).margin(0).children(listUI(), editorUI()),
            row("status"_id).margin(0).children(ellipsisLabel("message"_id), label("dirty"_id, ""))),
        customWidget("dialogs"_id, [] { return DialogLayer{}; }));
}
} // namespace annotation_ui
} // namespace voc::ui
