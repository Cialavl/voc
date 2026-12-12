export module voc.gui.shell;
import std;
import mkui;
import voc.gui.desktop_state;
export import voc.gui.components;
export import voc.gui.pages.gsv.synthesis;
export import voc.gui.pages.longcat.clone.page_studio;
export import voc.gui.pages.longcat.voice_library.page_library;
export import voc.gui.pages.longcat.workshop.slice_editor.page_slice_workbench;
export import voc.gui.pages.longcat.workshop.voice_batch.page_factory;
export import voc.gui.pages.outputs.page_results;
export import voc.gui.pages.rvc.page_rvc;
export import voc.gui.pages.rvc.realtime.page_realtime;
export import voc.gui.pages.rvc.training.page_train;
export import voc.gui.pages.system.logs.page;
export import voc.gui.pages.system.settings.page;
export import voc.workflows;

export extern "C++" {

// 页面集合：所有已迁移为 mkui(wg2) 控件树的页面在此汇总。
//   - 各 page_*.h 定义自己的 Page 结构（include "ui/pages.h" 取公共小件）；
//   - pages.h 不反向 include 页面头，避免循环依赖；
//   - Shell 持有 Pages，内容区按 app.page 分发到对应页面。

namespace voc::ui {

struct WorkshopPage {
    DesktopApp& app;
    SliceWorkbenchPage editor;
    FactoryPage factory;

    explicit WorkshopPage(DesktopApp& owner) : app(owner), editor(owner), factory(owner) {}
    void draw(const Rect& bounds);
};

struct Pages {
	SettingsPage settings;
	LogPage log;
	LibraryPage library;
	ResultsPage results;
	WorkshopPage workshop;
	RvcPage rvc;
	TrainPage train;
	GsvPage gsv;
	RealtimePage realtime;
	StudioPage studio;

	explicit Pages(DesktopApp& app)
		: settings(app), log(app), library(app), results(app), workshop(app), rvc(app), train(app),
		  gsv(app), realtime(app), studio(app) {}
    void draw(int index, const Rect& bounds);

};

} // namespace voc::ui

// 应用外壳：顶栏 / 侧栏 / 内容区 / 状态栏 + Toast 浮层（wg2 静态树组合）。
//
// mkui 化约定：
//   - 结构（布局 / 卡片 / 页面分发 / 弹窗）全部走 mkui：VBox / HBox / Card / Overlay /
//     ChildRegion / PopupModal / TickWidget（零高度每帧回调，见 pages.h）；
//   - 自绘视觉（logo / 图标 / 徽章 / 状态点 / 状态栏文字）只在 ChildRegion.body 渲染回调里，
//     回调沿用原来的屏幕坐标绘制方式（main 窗口铺满视口，窗口局部坐标 == 屏幕坐标）；
//   - 生命周期（新版）：Mk::MainWindow::setContent 会调用 Shell::setup(Mk::UiContext&)，
//     窗口级注册（快捷键 / 文件对话框轮询 / 系统文件拖入 / 主题字号钩子）全部收在这一处；
//     各组合控件声明 setup(Mk::UiContext&)，由框架 setupTree 沿控件树调用；
//   - 自定义控件/组件内嵌 ChromeSlot（状态随对象生命周期，方案 A）。

namespace voc::ui {

// 设计字号（未乘 DPI / 用户缩放）：建窗主题与字号钩子共用
inline constexpr float kDesignFontSize = 16.0f;

// ============ 顶栏 ============
struct HeaderWidget {
	static constexpr auto id = mk::Id("vocHeader");
	DesktopApp* app = nullptr;
	Rect rect{};

	using Root = mk::VBox<mk::Id("vocHeaderRoot"), mk::ChildRegion<mk::Id("vocHeaderBody")>>;
	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	mk::Size hint(const mk::Size& avail) const;
	mk::Policy policy() const { return mk::Policy{mk::Policy::Preferred, mk::Policy::Fixed}; }
	void setup(Mk::UiContext& ctx);
	void draw(const Rect& r) { rect = r; mk::layout(root, r); }
};

// ============ 侧栏 ============
struct SidebarWidget {
	static constexpr auto id = mk::Id("vocSidebar");
	DesktopApp* app = nullptr;
	Rect rect{};

	using Root = mk::VBox<mk::Id("vocSidebarRoot"), mk::ChildRegion<mk::Id("vocSidebarBody")>>;
	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	mk::Size hint(const mk::Size& avail) const;
	mk::Policy policy() const { return mk::Policy{mk::Policy::Fixed, mk::Policy::Preferred}; }
	void setup(Mk::UiContext& ctx);
	void draw(const Rect& r) { rect = r; mk::layout(root, r); }
};

// ============ 状态栏 ============
struct StatusWidget {
	static constexpr auto id = mk::Id("vocStatus");
	DesktopApp* app = nullptr;
	Rect rect{};

	using Root = mk::VBox<mk::Id("vocStatusRoot"), mk::ChildRegion<mk::Id("vocStatusBody")>>;
	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	mk::Size hint(const mk::Size& avail) const;
	mk::Policy policy() const { return mk::Policy{mk::Policy::Preferred, mk::Policy::Fixed}; }
	void setup(Mk::UiContext& ctx);
	void draw(const Rect& r) { rect = r; mk::layout(root, r); }
};

// ============ 帮助弹窗内容（mkui 自定义控件，在弹窗流式上下文里绘制） ============
struct HelpContent {
	static constexpr auto id = mk::Id("vocHelpContent");
	DesktopApp* app = nullptr;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	mk::Size hint(const mk::Size& avail) const;
	mk::Policy policy() const { return mk::Policy{}; }
	void draw(const Rect& r);
};

// ============ 帮助弹窗（mkui 模态：PopupModal + 自定义内容控件） ============
struct HelpModal {
	static constexpr auto id = mk::Id("vocHelpModal");
	DesktopApp* app = nullptr;

	using Root = mk::PopupModal<mk::Id("vocHelp"), HelpContent>;
	Root root;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	void setup(Mk::UiContext& ctx);
	void draw(const Rect& r);
};

// ============ 内容区：页面宿主（页面分发 + Toast + 帮助弹窗 + 帧率限制） ============
struct PageHost {
	static constexpr auto id = mk::Id("vocPageHost");
	DesktopApp* app = nullptr;
	Pages* pages = nullptr;
	mk::ToastHost* toasts = nullptr;
	HelpModal help;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	mk::Size hint(const mk::Size& avail) const;
	mk::Policy policy() const { return mk::Policy{mk::Policy::Expanding, mk::Policy::Expanding}; }
	void setup(Mk::UiContext& ctx);
	void draw(const Rect& r);
};

// ============ 外壳组合 ============
struct Shell {
	static constexpr auto id = mk::Id("vocShell");

	using ContentCard = mk::Card<mk::Id("vocContentCard"), PageHost>;
	using Body = mk::HBox<mk::Id("vocBody"), SidebarWidget, ContentCard>;
	using Column = mk::VBox<mk::Id("vocColumn"), HeaderWidget, Body, StatusWidget>;
	// 先更新间距，再测量整列。Tick 不作为 VBox 的一行参与间距计算。
	using Root = mk::Overlay<mk::Id("vocRoot"), TickWidget<mk::Id("vocShellTick")>, Column, mk::ToastHost>;

	Root root;
	Pages pages;
	Mk::wg2::ChromeSlot chromeSlot{};   // 内嵌状态槽（方案 A）

	explicit Shell(DesktopApp& app);

	// 控件树上下文初始化（MainWindow::setContent 调用）：
	//   注入控件引用的 DesktopApp / 页面集合 / Toast 宿主 → 配置外壳几何 →
	//   把窗口级注册（快捷键 / 文件对话框 / 系统文件拖入 / 主题字号钩子）从 main 收进来。
	void setup(Mk::UiContext& ctx);

private:
	DesktopApp* app_ = nullptr;
};

} // namespace voc::ui

}
