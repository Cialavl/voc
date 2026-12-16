import std;
import mkui;
import voc.gui.desktop_state;
import voc.gui.components;
import voc.gui.platform;
import voc.gui.main_window;
import voc.gui.theme;
import voc.gui.ui_dispatcher;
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
MainWindow::MainWindow(DesktopApp& app, AnnotationEditor& annotation) : app_(&app), annotation_(&annotation) {}

void MainWindow::init() {
    auto& app = *app_;
    auto& host = window.host();
    host.setScalePolicy({.designFontSize = kDesignFontSize, .userScale = app.cfg.font_scale});
    sync_client_minimum(host);
    host.setVsync(true);
    window.addAuxFont(.85f);
    configure_locale_font(host);
    mk::setMonoFontProvider([this] { return window.auxFont(); });

    mk::setStretch(window.root(), 1.f);
    mk::setStretch(window["body"_id], 1.f);
    auto& help = window["body"_id]["notices"_id].help;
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
        if (!annotation_ || !annotation_->request_exit()) return Mk::CloseAction::Reject;
        return Mk::CloseAction::Close;
    });
    window.onClosing([this] {
        closing_ = true;
        if (app_) app_->rvc_train_runner.set_completion_signal({});
        mk::setMonoFontProvider({});
        set_native_window(0);
        if (!layout_path_.empty()) window.host().saveLayout(layout_path_);
        pages_.reset();
    });
    set_native_window(host.nativeWindowHandle());
    apply_native_window_theme(app.cfg.light_theme);
    apply_window_icon();

    font_scale_ = app.cfg.font_scale;
    window.onFrame([this] { refresh(); });

    // 配置就绪前只显示外壳和加载状态；页面在配置应用后一次性绑定。
    mk::setVisible(window["toolbar"_id], false);
    mk::setVisible(window["body"_id], false);
    mk::setVisible(footer["progress"_id], false);
    mk::setVisible(footer["voice"_id], false);
    mk::setVisible(footer["totals"_id], false);
    footer["task"_id].text = app.status.empty() ? "正在读取工作区" : app.status;
}

void MainWindow::bind_pages_once(DesktopApp& app) {
    if (pages_ || bind_failed_ || !annotation_) return;
    try {
        pages_.emplace(main_ui::bind(window, app, *annotation_, indices_));
        pages().studio.onModelSettings = [this] {
            pages().settings["setTabs"_id].select(1);
            app_->page = screen::Settings;
        };
        pages().settings.onQuit = [this] { window.close(); };
        bind_navigation(app);
        bind_actions(app);
        mk::setVisible(window["toolbar"_id], true);
        mk::setVisible(window["body"_id], true);
        window.requestFrame();
    } catch (const std::exception& error) {
        pages_.reset();
        bind_failed_ = true;
        startup_error_ = error.what();
        window.requestFrame();
    }
}

void MainWindow::onMessage(RvcTrainingFinished) {
    if (app_) app_->poll_rvc_train();
    window.requestFrame();
}

void MainWindow::refresh() {
    if (!app_ || closing_ || !window.valid()) return;
    auto& app = *app_;
    dispatch_task_updates(app, mk::metrics::deltaTime());
    auto& footer = window["status"_id];
    if (app.config_loading() || app.cfg.root.empty()) {
        const bool loading = app.config_loading();
        footer["task"_id].text = loading ? "正在读取工作区"
            : (bind_failed_ ? "工作台初始化失败：" + startup_error_ : "工作区配置读取失败，请检查配置文件后重试");
        set_text_color(footer["task"_id], loading ? pal().text_muted : pal().danger);
        // 读取配置在后台进行；加载期间持续请求下一帧以便轮询任务完成。
        if (loading) window.requestFrame();
        return;
    }
    if (!pages_) {
        bind_pages_once(app);
        if (!pages_) {
            footer["task"_id].text = "工作台初始化失败：" + startup_error_;
            set_text_color(footer["task"_id], pal().danger);
            return;
        }
    }
    if (is_light_theme() != app.cfg.light_theme) {
        set_palette_for(app.cfg.light_theme);
        const auto theme = make_theme(app.cfg.light_theme, window.host().fontSize());
        window.events().emit(Mk::ThemeChanged{theme});
        window.host().setTheme(theme);
        apply_native_window_theme(app.cfg.light_theme);
    }
    if (font_scale_ != app.cfg.font_scale) {
        font_scale_ = app.cfg.font_scale;
        window.host().setScalePolicy({.designFontSize = kDesignFontSize, .userScale = font_scale_});
        if (annotation_) annotation_->sync_scale();
    }
    sync_client_minimum(window.host());
    pages_->gsv.annotation_panel.poll_editor();
    const auto bounds = window.contentRect();
    const auto fs = mk::metrics::fontSize();
    sync_navigation(app, bounds.w / fs, bounds.h / fs);
    sync_status(app, bounds.w / fs);
    // 首次资源/模型扫描同样在后台完成，目录就绪前保持按需续帧。
    if (!app.catalog_ready()) window.requestFrame();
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
    if (auto message = app->take_toast(); !message.empty())
        toasts.toast(std::move(message), 2.6f + mk::metrics::deltaTime());
    if (!toasts.items.empty()) mk::layout(toasts, area);
    if (std::exchange(app->show_help, false)) {
        const auto center = mk::mainViewportCenter();
        const float fs = mk::metrics::fontSize();
        const Vec2 size{std::min(30.f * fs, center.x * 1.93f), std::min(18.f * fs, center.y * 1.93f)};
        mk::setNextWindowSize(size);
        mk::setNextWindowPos({center.x - size.x * .5f, center.y - size.y * .5f});
        help.open = true;
    }
    mk::layout(help, {});
}

} // namespace voc::ui
