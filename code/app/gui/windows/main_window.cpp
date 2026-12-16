import std;
import mkui;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.main_window;
import voc.gui.theme;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc::ui {
using Mk::ui::operator""_id;
namespace {
void sync_client_minimum(Mk::WindowCore& host) {
    // 以实际字号 24 px 时的 800×720 为基准。只在字号变化时更新，拖动边框不改下限。
    const float scale = host.fontSize() / 24.f;
    const Mk::ClientPixels minimum{int(std::ceil(800.f * scale)), int(std::ceil(720.f * scale))};
    if (minimum != host.minimumClientSize()) host.setMinimumClientSize(minimum);
}
}
Workbench::~Workbench() {
    prefs.finish();
}

void Workbench::attach(Mk::Window<Workbench>& owner) {
    annotation.bind_main(owner);
    // 队列已满时保留未送达的种类，下一帧仍可从业务任务取回结果。
    auto missed = std::make_shared<std::atomic<unsigned>>(0u);
    auto signal = [sender = owner.endpoint<TaskCompleted>(), missed](TaskCompleted event) {
        return [sender, missed, event]() noexcept {
            if (!sender.post(event)) missed->fetch_or(1u << static_cast<unsigned>(event));
        };
    };
    window.onFrame([this, missed, id = owner.id()] {
        for (auto pending = missed->exchange(0); pending; pending &= pending - 1) {
            const auto task = std::countr_zero(pending);
            std::cerr << "[voc] MKUI window " << id.slot << ':' << id.generation
                      << " could not enqueue task " << task << " completion, collecting on frame\n";
            onMessage(static_cast<TaskCompleted>(task));
        }
        refresh();
    });
    prefs.notify(signal(TaskCompleted::Settings));
    player.notify(signal(TaskCompleted::Preview));
    voices.notify(signal(TaskCompleted::Voices));
    history.notify(signal(TaskCompleted::History));
    studio.notify(signal(TaskCompleted::Studio));
    synthesis.notify(signal(TaskCompleted::Gsv));
    conversion.notify(signal(TaskCompleted::Conversion));
    workshop.notify(signal(TaskCompleted::Workshop));
    live.notify(signal(TaskCompleted::Live));
    training.notify(signal(TaskCompleted::Training));
    prefs.load();
}

void Workbench::init() {
    auto& host = window.host();
    host.setScalePolicy({.designFontSize = kDesignFontSize, .userScale = prefs.cfg.font_scale});
    sync_client_minimum(host);
    host.setVsync(true);
    window.addAuxFont(.85f);
    configure_locale_font(host);
    mk::setMonoFontProvider([this] { return window.auxFont(); });

    mk::setStretch(window.root(), 1.f);
    mk::setStretch(window["body"_id], 1.f);
    auto& notices = window["body"_id]["notices"_id];
    auto& help = notices.help;
    help.flags = mk::winflags::NoTitleBar | mk::winflags::NoResize | mk::winflags::NoScrollbar;
    help["shortcuts"_id]["close"_id].onClick([] { mk::closePopup(); });
    auto& footer = window["status"_id];
    mk::setStretch(footer["task"_id], 1.f);
    mk::setSizeOverrides(footer["progress"_id], {.fixedWEm = 6.5f});
    // 布局路径只依赖可执行文件定位到的工作区，不等待异步配置加载。
    layout_path_ = path_join(path_join(find_workspace_root(), "config"), "layout.txt");
    ensure_directory(path_parent(layout_path_));
    if (!host.loadLayout(layout_path_)) host.centerOnPrimaryMonitor();
    window.onCloseRequest([this] {
        if (!annotation.request_exit()) return Mk::CloseAction::Reject;
        return Mk::CloseAction::Close;
    });
    window.onClosing([this] {
        closing_ = true;
        mk::setMonoFontProvider({});
        appearance.bind(0);
        if (!layout_path_.empty()) window.host().saveLayout(layout_path_);
        ready_ = false;
    });
    appearance.bind(host.nativeWindowHandle());
    appearance.apply_theme(prefs.cfg.light_theme);

    font_scale_ = prefs.cfg.font_scale;
    order_ = catalog_ui::destinations(window.find("book"_id));
    panel<SliceWorkbenchPage>().init();
    panel<GsvPage>().init();
    panel<StudioPage>().init();
    panel<LibraryPage>().init();
    panel<ResultsPage>().init();
    panel<SettingsPage>().init();
    module_output().init();
    panel<StudioPage>().onLibrary = [this] { select_page(screen::Library); };
    panel<StudioPage>().onResults = [this] { open(longcat_output); };
    panel<StudioPage>().onModelSettings = [this] {
        panel<SettingsPage>()["setTabs"_id].select(1);
        select_page(screen::Settings);
    };
    panel<LibraryPage>().onStudio = [this] { select_page(screen::Studio); };
    panel<TrainPage>().onConversion = [this] { open(rvc_tools[0]); };
    panel<SettingsPage>().onQuit = [this] { window.close(); };
    bind_navigation();

    // 配置就绪前只显示外壳和加载状态；组件已连接，依赖配置的初始化仍需等待。
    mk::setVisible(window["toolbar"_id], false);
    mk::setVisible(window["body"_id], false);
    mk::setVisible(footer["progress"_id], false);
    mk::setVisible(footer["voice"_id], false);
    mk::setVisible(footer["totals"_id], false);
    footer["task"_id].text = prefs.feedback.status.empty() ? "正在读取工作区" : prefs.feedback.status;
}

void Workbench::workspace_ready() {
    try {
        startup.apply(*this);
        voices.rescan_library();
        history.rescan_results();
        studio.out_name = studio.suggested_out_name();
        prefs.poll_models();
        panel<SliceWorkbenchPage>().load_defaults();
        panel<GsvPage>().load_defaults();
        window.events().emit(WorkspaceReady{});
        bind_actions();
        startup.select_start_page(*this);
        ready_ = true;
        mk::setVisible(window["toolbar"_id], true);
        mk::setVisible(window["body"_id], true);
        window.requestFrame();
    } catch (const std::exception& error) {
        ready_ = false;
        configure_failed_ = true;
        startup_error_ = error.what();
        window.requestFrame();
    }
}

// 在 UI 线程提取对应任务的结果，隐藏窗口也能收到完成消息。
void Workbench::onMessage(TaskCompleted event) {
    if (closing_ || !window.valid()) return;
    const float previous_load = studio.engine.progress;
    switch (event) {
    case TaskCompleted::Settings:
        if (prefs.poll_config()) workspace_ready();
        if (ready_) {
            prefs.poll_save();
            prefs.poll_models();
        }
        break;
    case TaskCompleted::Preview: player.poll(); break;
    case TaskCompleted::Voices: voices.poll(); break;
    case TaskCompleted::History: history.poll(); break;
    case TaskCompleted::Studio: studio.poll(); break;
    case TaskCompleted::Workshop: workshop.poll_factory(); workshop.poll_slicing(); break;
    case TaskCompleted::Conversion:
        conversion.poll_rvc();
        if (conversion.tools.rvc_tool.active()) conversion.tools.poll_rvc_model_tool();
        break;
    case TaskCompleted::Training: training.poll_rvc_train(); break;
    case TaskCompleted::Live:
        if (live.realtime.running || live.realtime_transitioning() || live.realtime_host.busy()) live.poll_realtime();
        break;
    case TaskCompleted::Gsv: synthesis.poll_training(); synthesis.poll_gsv(); break;
    }
    if (ready_) panel<StudioPage>().invalidate_progress(previous_load, progress.synthesis);
    window.requestFrame();
}

void Workbench::update_active_tasks() {
    if (!ready_) return;
    const int current = current_page();
    prefs.poll_models(current == screen::Studio || current == screen::Settings || current == screen::Gsv);
    // 渲染期间只读取活动任务的中间进度、设备统计和播放位置。
    if (player.active()) player.poll();
    if (studio.engine.loading() || studio.run.active() || studio.runner.busy()) studio.poll();
    if (workshop.factory.running) workshop.poll_factory();
    if (workshop.slice.running) workshop.poll_slicing();
    if (conversion.rvc.running) conversion.poll_rvc();
    if (conversion.tools.rvc_tool.active()) conversion.tools.poll_rvc_model_tool();
    if (training.rvc_train.running) training.poll_rvc_train();
    if (live.realtime.running || live.realtime_transitioning() || live.realtime_host.busy()) live.poll_realtime();
    if (synthesis.gsv_training_busy()) synthesis.poll_training();
    if (synthesis.gsv_busy()) synthesis.poll_gsv();
    startup.poll(*this, panel<ResultsPage>().filter);
}

void Workbench::refresh() {
    if (closing_ || !window.valid()) return;
    const float previous_load = studio.engine.progress, previous_run = progress.synthesis;
    update_active_tasks();
    progress.update(*this, mk::metrics::deltaTime());
    auto& footer = window["status"_id];
    if (!ready_) {
        const bool loading = prefs.config_loading();
        footer["task"_id].text = loading ? "正在读取工作区"
            : (configure_failed_ ? "工作台初始化失败：" + startup_error_ : prefs.feedback.status);
        set_text_color(footer["task"_id], loading ? pal().text_muted : pal().danger);
        return;
    }
    panel<StudioPage>().invalidate_progress(previous_load, previous_run);
    if (is_light_theme() != prefs.cfg.light_theme) {
        const auto theme = make_theme(prefs.cfg.light_theme, window.host().fontSize());
        window.host().setTheme(theme);
        appearance.apply_theme(prefs.cfg.light_theme);
    }
    if (font_scale_ != prefs.cfg.font_scale) {
        font_scale_ = prefs.cfg.font_scale;
        window.host().setScalePolicy({.designFontSize = kDesignFontSize, .userScale = font_scale_});
        annotation.sync_scale(*window.host().scalePolicy());
    }
    sync_client_minimum(window.host());
    if (current_page() != screen::Slices) panel<SliceWorkbenchPage>().leave_preview();
    panel<SliceWorkbenchPage>().update();
    startup.poll_editor(panel<SliceWorkbenchPage>());
    panel<GsvPage>().annotation_panel.poll_editor();
    const auto bounds = window.contentRect();
    const auto fs = mk::metrics::fontSize();
    sync_navigation(bounds.w / fs, bounds.h / fs);
    sync_status(bounds.w / fs);
}

void Workbench::show_help() {
    window["body"_id]["notices"_id].help.open = true;
}

void main_ui::ShortcutSheet::draw(const Rect&) {
    const float fs = mk::metrics::fontSize();
    root.spacing = fs * .55f;
    apply_button_style(root["close"_id], style_primary(pal(), fs), fs);
    const auto area = mk::metrics::screenContentRect();
    const auto start = mk::toWindowLocal({area.x, area.y});
    mk::layout(root, {start.x, start.y, area.w, area.h});
}

void main_ui::Notices::draw(const Rect& area) {
    if (auto message = feedback.take_toast(); !message.empty())
        toasts.toast(std::move(message), 2.6f + mk::metrics::deltaTime());
    if (!toasts.items.empty()) mk::layout(toasts, area);
    if (help.open) {
        const auto center = mk::mainViewportCenter();
        const float fs = mk::metrics::fontSize();
        const Vec2 size{std::min(30.f * fs, center.x * 1.93f), std::min(18.f * fs, center.y * 1.93f)};
        mk::setNextWindowSize(size);
        mk::setNextWindowPos({center.x - size.x * .5f, center.y - size.y * .5f});
    }
    mk::layout(help, {});
}

} // namespace voc::ui
