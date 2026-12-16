module voc.gui.annotation_window;
import std;
import mkui;
import voc.gui.components;
import voc.gui.main_window;
import voc.gui.platform;
import voc.gui.pages.gsv.gsv_i18n;
import voc.tasks.tasks;
import voc.workflows.workshop.data_job;
import gsv.core;
import voc.gui.annotation_session;
import voc.gui.annotation_playback;
import voc.gui.annotation_layout;

namespace voc::ui {
using Mk::ui::operator""_id;
using namespace annotation;

struct Preview {
    gsv::core::DecodedAudio audio;
    Peaks peaks;
};

struct AnnotationWindow {
    std::string title = gsv_caption("GPT-SoVITS 标注");
    Mk::Sender<CloseMainWindow> main;
    std::shared_ptr<Session> session;
    mk::MultiSelectModel selection;
    float fraction = 0.f;
    Page page;
    std::optional<Action> pending = Action::Open;
    std::string message;
    bool error = false, write_back = false;
    bool close_after = false, exit_after = false, discard = false;
    int text_id = 0;
    int check_step = 0;
    Playback playback;
    std::optional<Preview> clip;
    std::size_t cursor = 0;
    bool decoding = false, autoplay = false;
    tasks::Latest<Preview> decode;

    AnnotationWindow(Mk::Sender<CloseMainWindow> parent, std::shared_ptr<Session> job, bool in_place,
                     Mk::ScalePolicy scale)
        : main(std::move(parent)), session(std::move(job)), write_back(in_place), policy(scale) {}

    Mk::ScalePolicy policy;
    Mk::View<AnnotationWindow> window;
    auto layout() { return annotation_ui::layout(); }
    auto& items() { return window["review"_id]["content"_id]["manifest"_id]["items"_id]; }
    auto& detail() { return window["review"_id]["content"_id]["editor"_id]["detail"_id]; }
    auto& dialogs() { return window["dialogs"_id]; }

    void init() {
        // 与主窗口一致：调整窗口大小只重排控件，不缩放标注窗口的字号和元素。
        window.host().setScalePolicy(policy);
        configure_locale_font(window.host());
        window.host().setVsync(true);
        window.setFrameLimit(60.f);
        auto& review = window["review"_id];
        auto& content = review["content"_id];
        auto& list = items()["rows"_id];
        auto& gap = detail()["edits"_id]["gap"_id];
        auto& scrub = detail()["seek"_id];
        mk::setStretch(content, 1.f);
        mk::setStretch(content["editor"_id], 1.f);
        mk::setStretch(review["bar"_id]["fill"_id], 1.f);
        mk::setStretch(review["status"_id]["message"_id], 1.f);
        mk::setStretch(items()["heading"_id]["fill"_id], 1.f);
        mk::setStretch(items()["selection"_id]["fill"_id], 1.f);
        mk::setStretch(items()["paging"_id]["prev"_id], 1.f);
        mk::setStretch(items()["paging"_id]["next"_id], 1.f);
        mk::setStretch(list, 1.f);
        mk::setStretch(detail()["source"_id]["path"_id], 1.f);
        mk::setStretch(detail()["heading"_id]["fill"_id], 1.f);
        mk::setStretch(detail()["playback"_id]["time"_id], 1.f);
        mk::setStretch(detail()["edits"_id]["fill"_id], 1.f);
        mk::setStretch(detail()["transcript"_id], 1.f);
        mk::setSizeOverrides(gap, {.fixedWEm = 4.1f});
        detail()["wave"_id].seek = [this](float where) { if (!pending) seek(where); };
        detail()["transcript"_id].onChange = [this] { text_changed(); };
        detail()["source"_id]["copy"_id].onClick([this] {
            if (page.rows.empty()) return;
            mk::setClipboard(page.rows[page.focus].path);
            status(gsv_caption("路径已复制"));
        });
        dialogs().onResponse = [this](AnnotationPrompt::Choice choice) { respond(choice); };
        dialogs().onSave = [this] { submit(Action::Save); };
        list.multiSelect = &selection;
        list.border = false;
        list.text = [this](int i) {
            const auto& row = page.rows[i];
            auto label = std::format("{:02}   {}{}", page.first + i + 1, row.edited ? "*  " : "", row.name);
            // 同一录音可以对应多条标注，附上文本首行方便区分。
            auto end = std::min<std::size_t>(row.text.size(), 80);
            while (end && end < row.text.size() && (row.text[end] & 0xc0) == 0x80) --end;
            const std::string_view snippet(row.text.data(), end);
            if (!snippet.empty()) {
                label += "   ·   ";
                label += snippet.substr(0, snippet.find_first_of("\r\n"));
            }
            return label;
        };
        list.onSelect = [this](int i) {
            if (page.focus != i) {
                select(i);
                present();
            }
        };
        gap.name = "##gapSeconds";
        gap.flags = mk::inputtextflags::CharsDecimal;
        gap.setText("0");
        auto& paging = items()["paging"_id];
        paging["prev"_id].onClick([this] { submit(Action::Page, page.first - page.page_size); });
        paging["next"_id].onClick([this] { submit(Action::Page, page.first + page.rows.size()); });
        items()["selection"_id]["invert"_id].onClick([this] { invert(); });
        review["bar"_id]["save"_id].onClick([this] { submit(Action::Save); });
        auto& playbackBar = detail()["playback"_id];
        playbackBar["play"_id].onClick([this] { play(); });
        playbackBar["stop"_id].onClick([this] { stop(); status(gsv_caption("播放已停止")); });
        playbackBar["split"_id].onClick([this] { submit(Action::Split); });
        detail()["edits"_id]["merge"_id].onClick([this] { submit(Action::Merge); });
        detail()["edits"_id]["delete"_id].onClick([this] { submit(Action::Delete); });
        scrub.value = &fraction;
        scrub.format = "%.5f";
        scrub.hideValue = true;
        scrub.onChange = [this](float value) { seek(value); };
        window.onFrame([this] { update(); });
        window.onCloseRequest([this] {
            stop();
            if (pending) {
                close_after = true;
                window.requestFrame();
                return Mk::CloseAction::Reject;
            }
            if (!discard && page.dirty) {
                dialogs().prompt.open = true;
                window.requestFrame();
                return Mk::CloseAction::Reject;
            }
            return Mk::CloseAction::Close;
        });
        window.onClosing([this] {
            stop();
            if (session) session->finish();
            if (exit_after) request_main_close();
        });
    }

    bool request_main_close() const {
        if (main.post({})) return true;
        const auto id = window.parentId();
        std::cerr << "[voc] main window close request not queued for window " << id.slot << ':' << id.generation
                  << " (closed or queue full)\n";
        return false;
    }

    void status(std::string text, bool failed = false) {
        message = std::move(text);
        error = failed;
        window.requestFrame();
    }

    void stop() {
        if (auto pos = playback.position()) cursor = *pos;
        playback.stop();
        autoplay = false;
        if (decoding) decode.cancel();
        decoding = false;
    }

    void load_clip() {
        if (page.rows.empty() || decoding) return;
        decoding = true;
        decode.submit([path = page.rows[page.focus].preview](std::stop_token stop) {
            Preview preview;
            if (stop.stop_requested()) return preview;
            preview.audio = gsv::core::decode_audio(path);
            if (preview.audio.samples.empty() || preview.audio.sample_rate <= 0)
                throw std::runtime_error(gsv_caption("此音频没有可用采样"));
            if (!stop.stop_requested()) preview.peaks = compute_peaks(preview.audio.samples, 460);
            return preview;
        });
    }

    void text_changed() {
        page.rows[page.focus].edited = page.dirty = true;
        status(gsv_caption("有未保存的更改"));
    }

    void select(std::size_t index) {
        stop();
        clip.reset();
        page.focus = index;
        ++text_id;
        cursor = 0;
        status({});
        load_clip();
    }

    void play() {
        if (page.rows.empty()) return;
        if (!clip) {
            autoplay = true;
            load_clip();
            status(gsv_caption("正在解码试听音频"));
            return;
        }
        if (cursor >= clip->audio.samples.size()) cursor = 0;
        try {
            playback.start(clip->audio, cursor);
            status(gsv_caption("正在播放"));
        } catch (const std::exception& e) {
            status(e.what(), true);
        }
    }

    void seek(float fraction) {
        if (!clip) return;
        playback.stop();
        cursor = static_cast<std::size_t>(std::clamp<double>(fraction, 0., 1.) * clip->audio.samples.size());
        status({});
    }

    void invert() {
        for (int i = 0; i < std::ssize(page.rows); ++i)
            selection.setSelected(i, !selection.contains(i));
    }

    void submit(Action action, std::size_t target = 0) {
        if (pending) return;
        Request request{action, action == Action::Page ? target : page.first + page.focus};
        for (int i = 0; i < std::ssize(page.rows); ++i) {
            const auto& row = page.rows[i];
            if (row.edited) request.edits.emplace_back(page.first + i, row.text);
            if (selection.contains(i)) request.selected.push_back(page.first + i);
        }
        if (action == Action::Merge) {
            const auto& input = detail()["edits"_id]["gap"_id].text.get();
            const auto [end, code] = std::from_chars(input.data(), input.data() + input.size(), request.seconds);
            if (request.selected.size() < 2 || code != std::errc{} || end != input.data() + input.size() ||
                !std::isfinite(request.seconds) || request.seconds < 0 || request.seconds > 2) {
                status(gsv_caption("合并需要至少两条音频，间隔应在 0 至 2 秒内"), true);
                return;
            }
        }
        if (action == Action::Delete && request.selected.empty()) {
            status(gsv_caption("请选中要删除的条目"), true);
            return;
        }
        if (action == Action::Split) {
            if (request.selected.size() != 1 || request.selected.front() != request.focus || !clip ||
                cursor == 0 || cursor >= clip->audio.samples.size()) {
                status(gsv_caption("请选中一条音频并设置试听位置"), true);
                return;
            }
            request.seconds = static_cast<double>(cursor) / clip->audio.sample_rate;
        }
        stop();
        pending = action;
        session->submit(std::move(request));
        status(gsv_caption(action == Action::Save ? "正在保存标注" : "正在处理标注"));
    }

    void receive(Reply reply) {
        const auto action = *pending;
        pending.reset();
        if (!reply.error.empty()) {
            close_after = exit_after = false;
            status(std::move(reply.error), true);
            return;
        }
        page = std::move(reply.page);
        if (action != Action::Save) {
            selection.clear();
            if (!page.rows.empty()) selection.setSelected(static_cast<int>(page.focus), true);
            items()["rows"_id].scrollTo = static_cast<int>(page.focus);
            select(page.focus);
        } else if (!clip && !close_after) {
            load_clip();
        }
        switch (action) {
        case Action::Delete: status(gsv_caption("已删除选中条目。请保存标注")); break;
        case Action::Merge: status(gsv_caption("已合并。请保存标注")); break;
        case Action::Split: status(gsv_caption("已拆分。请保存标注")); break;
        case Action::Save: status(gsv_caption("已保存标注")); break;
        default: break;
        }
        if (std::exchange(close_after, false)) window.close();
    }

    void update() {
        if (!session) return;
        if (pending) {
            if (auto reply = session->poll()) receive(std::move(*reply));
        }
        if (auto result = decode.poll()) {
            decoding = false;
            try {
                if (result->second) std::rethrow_exception(result->second);
                clip = std::move(result->first);
                if (std::exchange(autoplay, false)) play();
            } catch (const std::exception& e) {
                autoplay = false;
                status(e.what(), true);
            }
            window.requestFrame();
        }
        if (auto pos = playback.position()) {
            cursor = *pos;
            if (!playback.active()) status(gsv_caption("播放已停止"));
        }
        present();
        if (playback.active() || decoding || pending) window.requestFrame();
    }

    void present();
    void respond(AnnotationPrompt::Choice choice);
};

void AnnotationWindow::present() {
    const auto& p = pal();
    const float fs = mk::metrics::fontSize();
    auto& review = window["review"_id];
    auto& bar = review["bar"_id];
    auto& content = review["content"_id];
    auto& footer = review["status"_id];
    auto& manifest = content["manifest"_id];
    auto& edit = content["editor"_id];
    auto& rows = items()["rows"_id];
    auto& paging = items()["paging"_id];
    auto& transport = detail()["playback"_id];
    auto& edits = detail()["edits"_id];
    const bool ready = !page.rows.empty();
    const float width = window.contentRect().w / fs;
    const float height = window.contentRect().h / fs;
    const float gap = fs * (height < 34.f ? .28f : .53f);
    review.marginX = review.marginY = fs * .76f;
    review.spacing = content.spacing = fs * .72f;
    items().spacing = detail().spacing = gap;
    style_card(manifest, fs);
    style_card(edit, fs);
    mk::setSizeOverrides(manifest, {.fixedWEm = std::clamp(width * .30f, 13.f, 21.f)});
    mk::setSizeOverrides(detail()["wave"_id], {.fixedHEm = std::clamp(height * .15f, 2.5f, 6.f)});
    mk::setEnabled(content, !pending);
    mk::setEnabled(edit, ready && !pending);
    bar["mode"_id].text = gsv_caption(write_back ? "写回原件" : "另存新清单");
    set_text_color(bar["mode"_id], write_back ? p.warning : p.success);
    bar["shortcut"_id].textColor = mk::ColorSlot::TextDisabled;
    mk::setEnabled(bar["save"_id], !pending);
    apply_button_style(bar["save"_id], style_primary(p, fs), fs);

    items()["heading"_id]["range"_id].text = std::format("{}–{} / {}",
        page.total ? page.first + 1 : 0, page.first + page.rows.size(), page.total);
    rows.rowCount = static_cast<int>(page.rows.size());
    rows.rowHeight = fs * 1.85f;
    auto& selectionBar = items()["selection"_id];
    selectionBar["count"_id].text = gsv_format("已选 {} 项", selection.size());
    set_text_color(selectionBar["count"_id], p.accent);
    apply_button_style(selectionBar["invert"_id], style_ghost(p, fs), fs);
    mk::setEnabled(selectionBar["invert"_id], ready);
    style_action_row(paging, fs);
    const auto secondary = style_secondary(p, fs);
    apply_button_style(paging["prev"_id], secondary, fs);
    apply_button_style(paging["next"_id], secondary, fs);
    mk::setEnabled(paging["prev"_id], page.first > 0);
    mk::setEnabled(paging["next"_id], page.first + page.rows.size() < page.total);

    auto& wave = detail()["wave"_id];
    auto& transcript = detail()["transcript"_id];
    auto* row = ready ? &page.rows[page.focus] : nullptr;
    detail()["filename"_id].text = row ? row->name : gsv_caption(pending ? "正在读取清单" : "清单为空");
    detail()["source"_id]["path"_id].text = row ? row->path : "";
    set_text_color(detail()["source"_id]["path"_id], p.text_dim);
    apply_button_style(detail()["source"_id]["copy"_id], style_ghost(p, fs), fs);
    detail()["heading"_id]["index"_id].text = row ? gsv_format("第 {} 条", page.first + page.focus + 1) : "";
    transcript.value = row ? &row->text : nullptr;
    transcript.revision = text_id;
    fraction = clip ? static_cast<float>(static_cast<double>(cursor) / clip->audio.samples.size()) : 0.f;
    wave.peaks = clip ? &clip->peaks : nullptr;
    wave.fraction = fraction;
    wave.decoding = decoding;
    mk::setEnabled(detail()["seek"_id], clip.has_value());
    transport["time"_id].text = clip ? gsv_format("{:.3f} 秒 / {:.3f} 秒",
        static_cast<double>(cursor) / clip->audio.sample_rate,
        static_cast<double>(clip->audio.samples.size()) / clip->audio.sample_rate) : "";
    apply_button_style(transport["play"_id], style_toggle(p, fs, playback.active()), fs);
    apply_button_style(transport["stop"_id], secondary, fs);
    apply_button_style(transport["split"_id], secondary, fs);
    mk::setEnabled(transport["stop"_id], playback.active() || decoding);
    mk::setEnabled(transport["split"_id], clip && selection.size() == 1 && selection.contains(static_cast<int>(page.focus)));
    apply_button_style(edits["merge"_id], secondary, fs);
    auto danger = style_ghost(p, fs);
    danger.text = p.danger;
    apply_button_style(edits["delete"_id], danger, fs);
    mk::setEnabled(edits["merge"_id], selection.size() > 1);
    mk::setEnabled(edits["delete"_id], !selection.empty());
    footer["message"_id].text = message.empty() ? gsv_caption("Ctrl 多选   ·   Shift 连选   ·   点击波形定位") : message;
    set_text_color(footer["message"_id], error ? p.danger : p.text_muted);
    footer["dirty"_id].text = page.dirty ? gsv_caption("未保存") : "";
    set_text_color(footer["dirty"_id], p.warning);
}

void AnnotationWindow::respond(AnnotationPrompt::Choice choice) {
    switch (choice) {
    case AnnotationPrompt::Choice::Accept:
        close_after = true;
        submit(Action::Save);
        break;
    case AnnotationPrompt::Choice::Discard:
        discard = true;
        window.close();
        break;
    case AnnotationPrompt::Choice::Cancel:
        exit_after = false;
        if (!clip) load_clip();
        break;
    case AnnotationPrompt::Choice::None: break;
    }
}

AnnotationEditor::AnnotationEditor() = default;
AnnotationEditor::~AnnotationEditor() = default;

AnnotationWindow* AnnotationEditor::live() const {
    return window_ ? window_->weak().get() : nullptr;
}

void AnnotationEditor::bind_main(const Mk::Window<Workbench>& parent) {
    create_child_ = [&parent, ref = parent.weak()](Mk::Floating placement, std::shared_ptr<Session> job, bool in_place) {
        if (!ref) throw std::runtime_error("主窗口已关闭");
        return std::make_unique<Mk::Window<AnnotationWindow>>(parent, placement, parent.endpoint<CloseMainWindow>(),
            std::move(job), in_place, parent.host().scalePolicy().value_or(Mk::ScalePolicy{}));
    };
}

void AnnotationEditor::open(std::string input, std::string output, bool in_place) {
    if (busy()) return;
    if (!create_child_) throw std::runtime_error("标注窗口未绑定主窗口");
    const auto dpi = mk::dpiScale();
    const auto [width, height] = Mk::workAreaSize(.66f, .73f, static_cast<int>(1040 * dpi), static_cast<int>(650 * dpi));
    auto job = std::make_shared<Session>();
    auto child = create_child_(Mk::Floating{}.size(width, height).center(), job, in_place);
    try {
        job->worker.submit([owner = job.get(), input = std::move(input), output = std::move(output),
                            in_place](std::stop_token stop) {
            return review_annotations(input, output, in_place, stop, [owner, stop](auto model, auto start, auto count) {
                owner->run(std::move(model), start, count, stop);
            });
        });
        child->show();
        window_ = std::move(child);
        session_ = std::move(job);
    } catch (...) {
        (*child)->pending.reset();
        child.reset();
        throw;
    }
}

std::optional<std::string> AnnotationEditor::poll() {
    if (!session_) return std::nullopt;
    auto result = session_->worker.poll();
    if (!result) return std::nullopt;
    session_.reset();
    if (result->second) {
        if (auto* screen = live()) {
            screen->pending.reset();
            // 后台会话已结束，不能再让未保存确认保留一个没有 worker 的编辑窗。
            screen->discard = true;
            screen->close_after = false;
            screen->exit_after = false;
            screen->stop();
            window_->close();
        }
        std::rethrow_exception(result->second);
    }
    if (window_ && !live()) window_.reset();
    return std::move(result->first);
}

bool AnnotationEditor::request_exit() {
    auto* screen = live();
    if (!screen) return true;
    screen->exit_after = true;
    window_->close();
    return false;
}

void AnnotationEditor::sync_scale(Mk::ScalePolicy policy) {
    if (live()) window_->host().setScalePolicy(policy);
}

float AnnotationEditor::preview_font_size() const {
    auto* host = window_ ? window_->weak().getWindow() : nullptr;
    return host ? host->fontSize() : 0.f;
}

std::uintptr_t AnnotationEditor::preview_handle() const {
    const auto* screen = live();
    if (!screen || !screen->clip || screen->pending) return 0;
    auto* host = window_->weak().getWindow();
    return host ? host->nativeWindowHandle() : 0;
}

// 只有 deployment.gui 的临时清单执行编辑步骤，普通自检只另存。
bool AnnotationEditor::exercise() {
    auto* view = live();
    if (!view || view->pending || view->error) return false;
    auto& page = view->page;
    auto& step = view->check_step;
    switch (step) {
    case 0:
        if (page.total != 11 || page.first != 0 || !view->clip) return false;
        view->detail()["wave"_id].peaks = nullptr;
        view->clip.reset();
        view->detail()["playback"_id]["play"_id].onClick();
        view->detail()["playback"_id]["stop"_id].onClick();
        if (view->decoding || view->autoplay) return false;
        view->items()["paging"_id]["next"_id].onClick();
        break;
    case 1:
        if (page.first != 10 || page.rows.size() != 1) return false;
        view->detail()["edits"_id]["delete"_id].onClick();
        break;
    case 2:
        if (page.first || page.total != 10 || !view->clip) return false;
        view->select(0);
        view->selection.clear();
        view->selection.setSelected(0, true);
        break;
    case 3:
        if (!view->clip) return false;
        view->detail()["seek"_id].onChange(.5f);
        view->detail()["playback"_id]["split"_id].onClick();
        break;
    case 4:
        if (page.total != 11 || page.focus != 1) return false;
        view->items()["selection"_id]["invert"_id].onClick();
        if (view->selection.size() != 9) return false;
        view->items()["selection"_id]["invert"_id].onClick();
        view->selection.setSelected(0, true);
        view->detail()["edits"_id]["gap"_id].setText("0.1");
        view->detail()["edits"_id]["merge"_id].onClick();
        break;
    case 5:
        if (page.total != 10 || page.rows.front().text != "samplesample" || !view->clip) return false;
        page.rows.front().text = "sample revised";
        view->text_changed();
        if (!view->request_main_close()) return false;
        break;
    case 6:
        if (!view->dialogs().prompt.alive || !view->exit_after) return false;
        view->dialogs().prompt["annotationPrompt"_id].choice = AnnotationPrompt::Choice::Cancel;
        view->window.requestFrame();
        break;
    case 7:
        if (view->dialogs().prompt.alive || view->exit_after || !page.dirty) return false;
        view->window.close();
        break;
    case 8:
        return view->dialogs().prompt.alive && !view->exit_after;
    }
    ++step;
    return false;
}

void AnnotationEditor::save_for_check() {
    auto* view = live();
    if (!view) return;
    if (view->dialogs().prompt.alive) {
        view->dialogs().prompt["annotationPrompt"_id].choice = AnnotationPrompt::Choice::Accept;
        view->window.requestFrame();
    } else {
        view->window["review"_id]["bar"_id]["save"_id].onClick();
        view->window.close();
    }
}

} // namespace voc::ui
