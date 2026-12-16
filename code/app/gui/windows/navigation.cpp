import std;
import mkui;
import voc.gui.components;
import voc.workflows;
import voc.gui.main_window;
import voc.gui.destinations;

namespace voc::ui {
using Mk::ui::operator""_id;

namespace {

constexpr float kSidebarWidth = 7.8f;

// 宽屏侧区读取业务状态，不持有任务副本。窄屏仍从各页的操作条和日志进入。
struct Monitor {
    std::string_view title;
    std::string state;
    std::array<std::pair<std::string_view, std::string>, 4> facts;
    const std::deque<LogLine>* events = nullptr;
    const Destination* next = nullptr;
};

Monitor monitor_for(voc::App& app, Pages& pages, int page) {
    const auto& cfg = app.cfg;
    switch (page) {
    case screen::Settings:
        return {"工作区", app.dirty_settings ? "有未保存的更改" : "设置已保存", {{
            {"界面缩放", std::format("{:.0f}%", cfg.font_scale * 100.f)},
            {"龙猫模型", app.models.longcat.ready ? "就绪" : "待配置"},
            {"GSV 模型", app.models.gsv_ready ? "就绪" : "待配置"}
        }}, &app.log_lines, &output_tools[0]};
    case screen::Factory: {
        const auto& f = app.factory;
        return {"制包进度", f.phase, {{
            {"处理进度", std::format("{} / {}", f.done, f.total)},
            {"已生成", std::format("{} 个音色", f.voices)},
            {"失败", std::to_string(f.failed)}
        }}, &f.lines, &longcat_tools[1]};
    }
    case screen::Conversion:
        if (pages.conversion.tab_index == 1) {
            const auto& t = app.rvc_tool;
            return {"模型处理", t.phase, {{
                {"耗时", std::format("{:.2f} 秒", t.elapsed_seconds)},
                {"状态", t.running ? "运行中" : t.done ? "已完成" : t.failed ? "失败" : "未开始"},
                {"产物", t.out_path.empty() ? "暂无" : "已写入"}
            }}, &t.lines, &rvc_tools[0]};
        }
        if (pages.conversion.tab_index == 2) {
            auto task = app.rvc_separation.snapshot();
            // R16：展示任务身份（来源 + 代次）；本任务输出数来自状态，不再拿全局结果数充数。
            const std::string source = task.source.empty()
                ? std::string("暂无")
                : task.running
                    ? task.source
                    : std::format("上次任务 · {}（第 {} 次）", task.source, task.generation);
            return {"音源分离", !task.error.empty() ? task.error : task.message.empty() ? "待命" : task.message, {{
                {"进度", std::format("{:.0f}%", task.progress * 100.f)},
                {"任务", task.running ? "运行中" : "空闲"},
                {"来源", source},
                {"本任务输出", std::to_string(task.outputs)}
            }}, &app.log_lines, &rvc_output};
        }
        {
            const auto& v = app.rvc;
            return {"文件变声", v.phase, {{
                {"变调", std::format("{:+} 半音", cfg.rvc_pitch)},
                {"音频时长", std::format("{:.1f} 秒", v.audio_seconds)},
                {"耗时", std::format("{:.2f} 秒", v.elapsed_seconds)}
            }}, &v.lines, &rvc_output};
        }
    case screen::Training: {
        const auto& t = app.rvc_train;
        return {"训练进度", t.phase, {{
            {"轮次", std::format("{} / {}", t.epoch, t.epochs ? t.epochs : cfg.rvc_train_epochs)},
            {"样本片段", std::to_string(t.segments)},
            {"耗时", std::format("{:.1f} 秒", t.elapsed_seconds)}
        }}, &t.lines, &rvc_tools[0]};
    }
    case screen::Gsv:
        if (pages.gsv.view == GsvPage::View::Data) {
            const auto& g = pages.gsv;
            return {"数据准备", "识别、校对后可制作数据集", {{
                {"识别清单", g.asr_panel.last_manifest().empty() ? "暂无" : "已生成"},
                {"标注输入", g.annotation_panel.input_manifest().empty() ? "未选择" : "已选择"},
                {"校对清单", g.annotation_panel.saved_manifest().empty() ? "暂无" : "已保存"}
            }}, &app.log_lines, &gsv_tools[2]};
        }
        {
            const auto t = app.gsv_training_status();
            return {"微调进度", t.message.empty() ? "待命" : t.message, {{
                {"训练步数", std::to_string(t.global_step)},
                {"进度", std::format("{:.0f}%", t.fraction * 100.f)},
                {"权重", t.weights.empty() ? "暂无" : "已写入"}
            }}, &app.log_lines, &gsv_tools[0]};
        }
    case screen::Realtime: {
        const auto& rt = app.realtime;
        return {"实时监听", rt.phase, {{
            {"采样率", rt.sample_rate ? std::format("{} Hz", rt.sample_rate) : "待连接"},
            {"平均推理", std::format("{:.1f} ms", rt.avg_infer_ms)},
            {"输出延迟", std::format("{:.1f} ms", rt.output_latency_ms)}
        }}, &app.log_lines, &rvc_tools[0]};
    }
    default: std::unreachable();
    }
}

// 工具条保留固定控件身份，切换模块只更新文案和可见性。
void for_tools(auto& bar, auto apply) {
    int i = 0;
    auto each = [&](auto&... controls) { (apply(controls, i++), ...); };
    each(bar["first"_id], bar["second"_id], bar["third"_id],
         bar["fourth"_id], bar["fifth"_id], bar["sixth"_id],
         bar["seventh"_id]);
}

} // namespace

ResultsPage& Workbench::module_output() {
    return window["body"_id]["content"_id]["moduleOutput"_id];
}

int Workbench::sidebar_page() const {
    const int leaf = window["body"_id]["content"_id]["book"_id].current.get();
    return static_cast<int>(std::ranges::find(indices_, leaf) - indices_.begin());
}

int Workbench::current_page() const {
    const int page = sidebar_page();
    return page == output_origin_ ? screen::ModuleResults : page;
}

void Workbench::select_page(int page) {
    if (page < 0 || page >= screen::Count) return;
    output_origin_ = -1;
    window["body"_id]["content"_id]["book"_id].select(indices_[page]);
    window.requestFrame();
}

void Workbench::open(const Destination& target) {
    if (target.page == screen::ModuleResults) {
        output_origin_ = sidebar_page();
        module_output().filter = target.filter;
        window.requestFrame();
        return;
    }
    select_page(target.page);
    if (target.page == screen::Results) pages().results.filter = target.filter;
    if (target.page == screen::Conversion) pages().conversion.tab_index = target.view;
    if (target.page == screen::Gsv) pages().gsv.select_view(target.view);
}

bool Workbench::selected(const Destination& target) {
    if (target.page != current_page()) return false;
    switch (target.page) {
    case screen::Results: return pages().results.filter == target.filter;
    case screen::ModuleResults: return module_output().filter == target.filter;
    case screen::Conversion: return pages().conversion.tab_index == target.view;
    case screen::Gsv: return static_cast<int>(pages().gsv.view) == target.view;
    default: return true;
    }
}

void Workbench::bind_navigation() {
    auto& bar = window["toolbar"_id];
    auto& content = window["body"_id]["content"_id];
    auto& book = content["book"_id];
    auto& monitor = content["monitor"_id];
    auto& events = monitor["recent"_id]["events"_id];
    mk::setStretch(content, 1.f);
    mk::setStretch(book, 1.f);
    auto& output = content["moduleOutput"_id];
    mk::setStretch(output, 1.f);
    mk::setStretch(bar["fill"_id], 1.f);
    mk::setStretch(monitor["recent"_id], 1.f);
    mk::setStretch(events["lines"_id], 1.f);
    mk::setStretch(events["head"_id]["grow"_id], 1.f);
    mk::setSizeOverrides(book.nav(), {.fixedWEm = kSidebarWidth});
    book.root["main"_id].marginX = 0.f;
    book.root["main"_id].marginY = 0.f;
    mk::setVisible(book.footer(), false);
    bar["menu"_id].onClick([this] { menu_choice_ = !menu_open_; });
    auto& tools = bar["tools"_id];
    tools.current = &tool_index_;
    tools.items = tool_labels_.data();
    mk::setStretch(tools, 1.f);
    bar["help"_id].onClick([this] { show_help(); });
    bar["theme"_id].onClick([this] {
        workflows.cfg.light_theme = !workflows.cfg.light_theme;
        workflows.save_settings();
    });
    for_tools(bar, [this](auto& item, int i) {
        item.onClick([this, i] {
            auto tools = navigation_for(sidebar_page()).tools;
            if (i < std::ssize(tools)) open(tools[i]);
        });
    });
    monitor["summary"_id]["facts"_id]["related"_id].onClick([this] {
        if (routed_ == current_page()) open(*monitor_for(workflows, pages(), routed_).next);
    });
    events["head"_id]["log"_id].onClick([this] { open(system_tools[0]); });
    auto& lines = events["lines"_id];
    lines.border = false;
    lines.text = [this](int row) {
        if (!events_ || row >= std::ssize(*events_)) return std::string{};
        const auto& line = events_->at(row);
        return line.text.substr(0, line.text.find('\n'));
    };
    lines.onActivate = [this](int) { open(system_tools[0]); };
}

void Workbench::sync_navigation(float width, float height) {
    auto& app = workflows;
    auto& bar = window["toolbar"_id];
    auto& content = window["body"_id]["content"_id];
    auto& book = content["book"_id];
    auto& monitor = content["monitor"_id];
    const float fs = mk::metrics::fontSize();
    const auto& p = pal();
    // 侧栏与快捷键直接改选页簿。模块输出只覆盖内容，保留目录中当前的来源页。
    if (output_origin_ != sidebar_page()) output_origin_ = -1;
    if (routed_ == current_page() && tool_index_ != synced_tool_) {
        const auto tools = navigation_for(sidebar_page()).tools;
        if (tool_index_ >= 0 && tool_index_ < std::ssize(tools)) open(tools[tool_index_]);
    }
    const int current = current_page();
    const bool local_output = current == screen::ModuleResults;
    // 重新从目录进入工作区输出时显示全部记录，各筛选范围的滚动位置保留在页面中。
    if (routed_ == screen::Results && current != screen::Results) pages().results.filter.clear();
    // 普通表单交由 MKUI 布局。只在活动页同步属性和异步任务进度。
    const float body_height = std::max(0.f, height * fs - mk::hintOf(bar, {}).h
        - mk::hintOf(window["status"_id], {}).h - 2.f * fs * .65f);
    switch (current) {
    case screen::Factory: pages().factory.refresh(app.factory, app.cfg); break;
    case screen::Conversion: pages().conversion.refresh(body_height); break;
    case screen::Realtime: pages().realtime.refresh(body_height); break;
    case screen::Training: pages().training.refresh(body_height); break;
    case screen::Log: pages().log.refresh(); break;
    }
    if (local_output || current == screen::Results) {
        auto& output = local_output ? module_output() : pages().results;
        output.sync_list(routed_ != current);
    }
    routed_ = current;
    const auto nav = navigation_for(sidebar_page());
    menu_open_ = menu_choice_.value_or(width >= 60.f);
    // 模块输出只替换内容区。目录保留原来的选中项，窄屏收起目录时不占宽度。
    mk::setVisible(content["moduleOutput"_id], local_output);
    mk::setVisible(book.root["main"_id], !local_output);
    mk::setVisible(book, !local_output || menu_open_);
    mk::setSizeOverrides(book, local_output ? mk::SizeOverrides{.fixedWEm = kSidebarWidth} : mk::SizeOverrides{});
    mk::setVisible(book.nav(), menu_open_);
    if (current != screen::Gsv) pages().gsv.leave();
    const float pad = fs * .67f;
    if (layout_font_size_ != fs) {
        layout_font_size_ = fs;
        window.setPadding({pad, pad, pad, pad});
        window.root().spacing = fs * .65f;
    }
    content.spacing = fs * .65f;
    const bool narrow = width < 54.f;
    auto& menu = bar["menu"_id];
    menu.label = width < 33.f ? std::string("目录") : std::format("目录  ·  {}", nav.title);
    mk::setStyle(menu, style_toggle(p, fs, menu_open_));
    const float menu_width = width < 33.f ? 3.5f : 7.8f;
    mk::setSizeOverrides(menu, {.fixedWEm = menu_width, .fixedHEm = 1.9f});
    auto& theme = bar["theme"_id];
    auto& help = bar["help"_id];
    theme.label = app.cfg.light_theme ? "深色" : "浅色";
    help.label = narrow ? "F1" : "快捷键";
    auto utility = style_secondary(p, fs);
    utility.padding = Vec2{fs * .62f, fs * .45f};
    apply_button_style(theme, utility, fs);
    apply_button_style(help, utility, fs);
    bar.spacing = fs * .32f;

    // 以真实字宽计算，字号放大或 RVC 七项横排放不下时保留所有目的地。
    const float inset = narrow ? .4f : .7f;
    float required = (menu_width + 3.5f) * fs + mk::sizeOf(theme).fixedW + mk::sizeOf(help).fixedW;
    for (const auto& tool : nav.tools)
        required += mk::metrics::textSize(tool.label).x + fs * (2.f * inset + .32f);
    const bool folded = required > width * fs;
    auto& picker = bar["tools"_id];
    mk::setVisible(picker, folded);
    mk::setVisible(bar["fill"_id], !folded);
    picker.count = static_cast<int>(nav.tools.size());
    tool_index_ = -1;
    for_tools(bar, [&](auto& item, int i) {
        const bool present = i < std::ssize(nav.tools);
        mk::setVisible(item, present && !folded);
        if (!present) return;
        const auto& tool = nav.tools[i];
        tool_labels_[i] = tool.label;
        const bool active = selected(tool);
        if (!folded) {
            item.label = tool.label;
            auto style = active ? style_primary(p, fs) : style_ghost(p, fs);
            style.padding = Vec2{fs * inset, fs * .45f};
            apply_button_style(item, style, fs);
        }
        if (active) {
            tool_index_ = i;
            auto title = std::format("声匠   /   {}   /   {}", nav.title, tool.label);
            if (title_ != title) {
                title_ = std::move(title);
                window.setTitle(title_);
            }
        }
    });
    synced_tool_ = tool_index_;
    const bool show = width >= (menu_open_ ? 65.f : 57.f) && height >= 29.f &&
        (current == screen::Settings || current == screen::Factory || current == screen::Training || current == screen::Realtime ||
         (current == screen::Conversion && pages().conversion.tab_index != 3) || (current == screen::Gsv && pages().gsv.view != GsvPage::View::Synthesis));
    mk::setVisible(monitor, show);
    if (!show) return;
    const auto data = monitor_for(app, pages(), current);
    mk::setSizeOverrides(monitor, {.fixedWEm = std::clamp(width * .24f, 16.f, 22.f)});
    auto& summary = monitor["summary"_id];
    style_card(summary, fs);
    mk::setSizeOverrides(summary, {.fixedHEm = data.facts[3].first.empty() ? 13.7f : 15.6f});
    auto& facts = summary["facts"_id];
    facts.spacing = fs * .38f;
    facts["heading"_id].text = std::string(data.title);
    facts["state"_id].text = data.state;
    set_text_color(facts["state"_id], p.accent);
    auto update = [&](auto& item, std::size_t index) {
        item.key = data.facts[index].first;
        item.value = data.facts[index].second;
    };
    update(facts["one"_id], 0);
    update(facts["two"_id], 1);
    update(facts["three"_id], 2);
    auto& fourth = facts["four"_id];
    mk::setVisible(fourth, !data.facts[3].first.empty());
    if (!data.facts[3].first.empty()) update(fourth, 3);
    auto& related = facts["related"_id];
    related.label = data.next == &output_tools[0] ? "全部输出" : data.next->label;
    apply_button_style(related, style_secondary(p, fs), fs);
    auto& recent = monitor["recent"_id];
    style_card(recent, fs);
    auto& heading = recent["events"_id]["head"_id];
    heading["heading"_id].text = data.events == &app.log_lines ? "最近日志" : "任务日志";
    apply_button_style(heading["log"_id], style_ghost(p, fs), fs);
    auto& lines = recent["events"_id]["lines"_id];
    const auto& source = *data.events;
    if (events_ != data.events || lines.rowCount != std::ssize(source) ||
        (!source.empty() && last_event_ != source.back().text)) {
        events_ = data.events;
        last_event_ = source.empty() ? std::string{} : source.back().text;
        lines.rowCount = static_cast<int>(source.size());
        lines.scrollTo = static_cast<int>(source.size()) - 1;
    }
}

} // namespace voc::ui
