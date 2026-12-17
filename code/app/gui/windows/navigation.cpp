import std;
import mkui;
import voc.gui.components;
import voc.gui.main_window;
import voc.gui.destinations;

namespace voc::ui {
using Mk::ui::operator""_id;

namespace {

constexpr float kSidebarWidth = 7.8f;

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
    return order_.at(leaf);
}

int Workbench::current_page() const {
    const int page = sidebar_page();
    return page == output_origin_ ? screen::ModuleResults : page;
}

void Workbench::select_page(int page) {
    if (page < 0 || page >= screen::Count) return;
    output_origin_ = -1;
    window["body"_id]["content"_id]["book"_id].select(static_cast<int>(std::ranges::find(order_, page) - order_.begin()));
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
    if (target.page == screen::Results) panel<ResultsPage>().filter = target.filter;
    if (target.page == screen::Conversion) panel<RvcPage>().tab_index = target.view;
    if (target.page == screen::Gsv) panel<GsvPage>().select_view(target.view);
}

bool Workbench::selected(const Destination& target) {
    if (target.page != current_page()) return false;
    switch (target.page) {
    case screen::Results: return panel<ResultsPage>().filter == target.filter;
    case screen::ModuleResults: return module_output().filter == target.filter;
    case screen::Conversion: return panel<RvcPage>().tab_index == target.view;
    case screen::Gsv: return static_cast<int>(panel<GsvPage>().view) == target.view;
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
        prefs.cfg.light_theme = !prefs.cfg.light_theme;
        prefs.dirty_settings = true;
    });
    for_tools(bar, [this](auto& item, int i) {
        item.onClick([this, i] {
            auto tools = navigation_for(sidebar_page()).tools;
            if (i < std::ssize(tools)) open(tools[i]);
        });
    });
    monitor["summary"_id]["facts"_id]["related"_id].onClick([this] {
        if (related_ && routed_ == current_page()) open(*related_);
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
    if (routed_ == screen::Results && current != screen::Results) panel<ResultsPage>().filter.clear();
    menu_open_ = menu_choice_.value_or(width >= 60.f);
    Monitor data{};
    const bool wide = width >= (menu_open_ ? 65.f : 57.f) && height >= 29.f;
    PageStatus state;
    if (!local_output) catalog_ui::visit(book, current, [&](auto& page) {
        if constexpr (requires { page.refresh(); }) page.refresh();
        if constexpr (std::same_as<std::remove_cvref_t<decltype(page)>, ResultsPage>) page.sync_list(routed_ != current);
        state = page.status();
        if constexpr (requires { page.monitor(); }) {
            if (wide) data = page.monitor();
        }
    });
    if (local_output) {
        module_output().sync_list(routed_ != current);
        state = module_output().status();
    }
    sync_status(width, std::move(state));
    routed_ = current;
    const auto nav = navigation_for(sidebar_page());
    // 模块输出只替换内容区。目录保留原来的选中项，窄屏收起目录时不占宽度。
    mk::setVisible(content["moduleOutput"_id], local_output);
    mk::setVisible(book.root["main"_id], !local_output);
    mk::setVisible(book, !local_output || menu_open_);
    mk::setSizeOverrides(book, local_output ? mk::SizeOverrides{.fixedWEm = kSidebarWidth} : mk::SizeOverrides{});
    mk::setVisible(book.nav(), menu_open_);
    if (current != screen::Gsv) panel<GsvPage>().leave();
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
    theme.label = prefs.cfg.light_theme ? "深色" : "浅色";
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
    related_ = data.next;
    mk::setVisible(monitor, related_ != nullptr);
    if (!related_) return;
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
    heading["heading"_id].text = data.events == &prefs.log.log_lines ? "最近日志" : "任务日志";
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
