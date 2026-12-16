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
    static_assert(screen::Count < std::numeric_limits<unsigned>::digits);
    auto missed = std::make_shared<std::atomic<unsigned>>(0u);
    auto signal = [sender = owner.endpoint<TaskCompleted>(), missed](TaskCompleted event) {
        return [sender, missed, event]() noexcept {
            if (!sender.post(event)) missed->fetch_or(1u << event.page);
        };
    };
    window.onFrame([this, missed, id = owner.id()] {
        for (auto pending = missed->exchange(0); pending; pending &= pending - 1) {
            const auto task = std::countr_zero(pending);
            std::cerr << "[voc] MKUI window " << id.slot << ':' << id.generation
                      << " could not enqueue task " << task << " completion, collecting on frame\n";
            onMessage(TaskCompleted{task});
        }
        refresh();
    });
    const auto shared = signal({});
    prefs.notify(shared);
    player.notify(shared);
    voices.notify(shared);
    history.notify(shared);
    catalog_ui::each(window.find("book"_id), [&](auto& page) {
        if constexpr (requires { page.notify(shared); }) page.notify(signal({page.destination}));
    });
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
    int index = 0;
    catalog_ui::each(window.find("book"_id), [&](auto& page) {
        order_.at(index++) = page.destination;
        // component 的 init 由 MKUI 调用。自定义控件在子树装配后绑定交互。
        if constexpr (!requires { page.ui; } && requires { page.init(); }) page.init();
    });
    panel<SettingsPage>().connect(panel<StudioPage>().synthesis, panel<GsvPage>().synthesis.gsv);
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
        prefs.poll_models();
        catalog_ui::each(window.find("book"_id), [](auto& page) {
            if constexpr (requires { page.load_defaults(); }) page.load_defaults();
        });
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
    if (event.page == screen::Count) {
        if (prefs.poll_config()) workspace_ready();
        if (ready_) {
            prefs.poll_save();
            prefs.poll_models();
            player.poll();
            voices.poll();
            history.poll();
        }
    } else {
        catalog_ui::visit(window.find("book"_id), event.page, [](auto& page) {
            if constexpr (requires { page.poll(true); }) page.poll(true);
        });
    }
    window.requestFrame();
}

void Workbench::refresh() {
    if (closing_ || !window.valid()) return;
    auto& footer = window["status"_id];
    if (!ready_) {
        const bool loading = prefs.config_loading();
        footer["task"_id].text = loading ? "正在读取工作区"
            : (configure_failed_ ? "工作台初始化失败：" + startup_error_ : prefs.feedback.status);
        set_text_color(footer["task"_id], loading ? pal().text_muted : pal().danger);
        return;
    }
    const auto current = current_page();
    prefs.poll_models(current == screen::Studio || current == screen::Settings || current == screen::Gsv);
    if (player.active()) player.poll();
    // 仅运行中的任务需要中间进度。切页后仍可从设置页看到模型加载进度。
    catalog_ui::each(window.find("book"_id), [](auto& page) {
        if constexpr (requires { page.poll(false); }) page.poll(false);
    });
    startup.poll(*this, panel<ResultsPage>().filter);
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
    if (current != screen::Slices) panel<SliceWorkbenchPage>().leave_preview();
    // 切片编辑器还要合并流式返回的片段，即使当前正在浏览其他页。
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
