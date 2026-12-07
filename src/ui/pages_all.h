#pragma once
// 页面集合：所有已迁移为 mkui(wg2) 控件树的页面在此汇总。
//   - 各 page_*.h 定义自己的 Page 结构（include "ui/pages.h" 取公共小件）；
//   - pages.h 不反向 include 页面头，避免循环依赖；
//   - Shell 持有 Pages，内容区按 app.page 分发到对应页面。
#include "ui/pages.h"

#include "ui/page_factory.h"
#include "ui/page_library.h"
#include "ui/page_results.h"
#include "ui/page_slice_workbench.h"
#include "ui/page_gsv.h"
#include "ui/page_realtime.h"
#include "ui/page_rvc.h"
#include "ui/page_train.h"
#include "ui/page_studio.h"

namespace voc::ui {

struct Pages {
	SettingsPage settings;
	LogPage log;
	LibraryPage library;
	ResultsPage results;
	FactoryPage factory;
	SliceWorkbenchPage slice;   // 龙猫 · 语音切片工作台
	RvcPage rvc;
	TrainPage train;
	GsvPage gsv;
	RealtimePage realtime;
	StudioPage studio;

	explicit Pages(App& app)
		: settings(app), log(app), library(app), results(app), factory(app), slice(app), rvc(app), train(app),
		  gsv(app), realtime(app), studio(app) {}
};

} // namespace voc::ui
