#pragma once
#include "app/gui/pages/system/settings/page.h"
#include "app/gui/pages/system/logs/page.h"
// 页面集合：所有已迁移为 mkui(wg2) 控件树的页面在此汇总。
//   - 各 page_*.h 定义自己的 Page 结构（include "ui/pages.h" 取公共小件）；
//   - pages.h 不反向 include 页面头，避免循环依赖；
//   - Shell 持有 Pages，内容区按 app.page 分发到对应页面。
#include "app/gui/components/pages.h"

#include "app/gui/pages/longcat/workshop/voice_batch/page_factory.h"
#include "app/gui/pages/longcat/voice_library/page_library.h"
#include "app/gui/pages/outputs/page_results.h"
#include "app/gui/pages/longcat/workshop/slice_editor/page_slice_workbench.h"
#include "app/gui/pages/gsv/synthesis/page_gsv.h"
#include "app/gui/pages/rvc/realtime/page_realtime.h"
#include "app/gui/pages/rvc/page_rvc.h"
#include "app/gui/pages/rvc/training/page_train.h"
#include "app/gui/pages/longcat/clone/page_studio.h"

namespace voc::ui {

struct WorkshopPage {
    App& app;
    SliceWorkbenchPage editor;
    FactoryPage factory;

    explicit WorkshopPage(App& owner) : app(owner), editor(owner), factory(owner) {}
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

	explicit Pages(App& app)
		: settings(app), log(app), library(app), results(app), workshop(app), rvc(app), train(app),
		  gsv(app), realtime(app), studio(app) {}
    void draw(int index, const Rect& bounds);

};

} // namespace voc::ui
