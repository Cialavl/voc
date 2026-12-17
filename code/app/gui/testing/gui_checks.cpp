module;
#include <windows.h>

module voc.gui.testing;
import std;
import mkui;
import voc.gui.main_window;
import voc.gui.destinations;
import voc.gui.annotation_window;
import voc.gui.theme;
import voc.gui.window_capture;
import voc.foundation.paths;

extern "C++" {
namespace voc {
struct PlaybackFixture {
    static void show(PreviewPlayer& player) { player.source_ = player.wave_path(); }
};
}
}

namespace voc::ui {
using Mk::ui::operator""_id;
namespace {

// 一帧推进一个步骤。让 MKUI 主循环处理 SDL 事件、后台投递和 Vulkan 交换链。
class GuiChecks {
    using Clock = std::chrono::steady_clock;
    using Step = std::move_only_function<bool()>;
    std::deque<Step> steps_;
    Mk::WindowRef<Workbench> main_;
    const std::string& directory_;
    WindowCapture capture_;
    bool finished_ = false;

public:
    GuiChecks(Mk::WindowRef<Workbench> main, const std::string& directory)
        : main_(main), directory_(directory) {}

    void action(std::move_only_function<void()> fn) {
        steps_.emplace_back([fn = std::move(fn)]() mutable {
            fn();
            return true;
        });
    }

    void until(const char* name, int seconds, Step ready) {
        steps_.emplace_back([this, name, seconds, ready = std::move(ready), deadline = Clock::time_point{}]() mutable {
            if (deadline == Clock::time_point{}) deadline = Clock::now() + std::chrono::seconds(seconds);
            if (ready()) return true;
            if (Clock::now() >= deadline) {
                std::cerr << "[voc] GUI check timed out: " << name << '\n';
                main_.close();
            }
            return false;
        });
    }

    // 每帧调用一次 step；step 返回 true 表示本段完成。用于逐帧驱动窗口尺寸变化。
    void each(const char* name, int maxFrames, Step step) {
        steps_.emplace_back([this, name, maxFrames, step = std::move(step), frames = 0]() mutable {
            if (step()) return true;
            if (++frames >= maxFrames) {
                std::cerr << "[voc] GUI check timed out: " << name << '\n';
                main_.close();
            }
            return false;
        });
    }

    void shot(const std::string& name, std::function<std::uintptr_t()> target = {}) {
        // 等待切页、换肤和异步呈现，避免在设置界面的同一帧截取上一页。
        steps_.emplace_back([this, target = std::move(target), path = voc::path_join(directory_, name + ".bmp"), frames = 0]() mutable {
            if (++frames < 6) return false;
            const auto status = capture_.save(target ? target() : main_.getWindow()->nativeWindowHandle(), voc::to_path(path));
            if (status == CaptureStatus::saved) return true;
            if (status == CaptureStatus::failed || frames >= 90) {
                std::cerr << "[voc] GUI screenshot failed: " << path << '\n';
                main_.close();
            }
            return false;
        });
    }

    bool run() {
        auto* w = main_.getWindow();
        if (!w) return false;
        w->setContinuousRendering(true);
        w->setFrameLimit(!env_utf8("VOC_GUI_RESIZE_CHECK").empty() ? 60.0f : 30.0f);
        w->onFrame([this] {
            if (!main_) return;
            if (steps_.empty()) {
                finished_ = true;
                main_.close();
            } else if (steps_.front()()) {
                steps_.pop_front();
            }
        });
        main_.show();
        Mk::engine().run();
        return finished_;
    }
};

bool bitmap_matches(const std::string& path, int width, int height) {
    std::ifstream stream(voc::to_path(path), std::ios::binary);
    BITMAPFILEHEADER file{};
    BITMAPINFOHEADER info{};
    if (!stream.read(reinterpret_cast<char*>(&file), sizeof(file)) ||
        !stream.read(reinterpret_cast<char*>(&info), sizeof(info))) return false;
    const std::size_t stride = (static_cast<std::size_t>(width) * 3 + 3) & ~std::size_t{3};
    std::error_code error;
    const auto bytes = std::filesystem::file_size(voc::to_path(path), error);
    return !error && file.bfType == 0x4d42 && info.biWidth == width && info.biHeight == height &&
           info.biBitCount == 24 && bytes == sizeof(file) + sizeof(info) + stride * static_cast<std::size_t>(height);
}

bool resize_client(HWND hwnd, int width, int height) {
    RECT window{}, client{};
    if (!GetWindowRect(hwnd, &window) || !GetClientRect(hwnd, &client)) return false;
    const int frame_w = (window.right - window.left) - (client.right - client.left);
    const int frame_h = (window.bottom - window.top) - (client.bottom - client.top);
    return SetWindowPos(hwnd, nullptr, 0, 0, width + frame_w, height + frame_h,
               SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER) != FALSE;
}

bool client_is(HWND hwnd, int width, int height) {
    RECT client{};
    return hwnd && GetClientRect(hwnd, &client) && client.right - client.left == width &&
           client.bottom - client.top == height;
}

// 在同一进程内逐帧拖动窗口边框，验证实时重排、紧凑断点、字体稳定和渲染尺寸恢复，
// 不再只验证三个独立启动的静态窗口。由 VOC_GUI_RESIZE_CHECK 单独启用，
// 不改变常规截图用例的帧数与预期数量。
bool run_resize_checks(GuiChecks& checks, Mk::WindowRef<Workbench> main, Workbench& app,
    const std::string& directory, bool passed) {
    using Clock = std::chrono::steady_clock;
    struct Sweep {
        HWND hwnd{};
        int width{}, height{}, start_w{}, start_h{};
        float base_font{}, min_font{}, max_font{};
        double max_gap_ms{};
        int animation_frames{};
        bool failed{};
    } sweep;
    const auto fail = [&](const std::string& message) {
        std::cerr << "[voc] resize check: " << message << '\n';
        sweep.failed = true;
    };
    const auto note_font = [&] {
        if (!main || !main.getWindow()) return;
        const float value = main.getWindow()->fontSize();
        if (sweep.base_font <= 0.0f) sweep.base_font = sweep.min_font = sweep.max_font = value;
        sweep.min_font = std::min(sweep.min_font, value);
        sweep.max_font = std::max(sweep.max_font, value);
        if (std::abs(value - sweep.base_font) > 0.05f)
            fail(std::format("窗口尺寸变化改变了字号：{:.2f} -> {:.2f} px", sweep.base_font, value));
    };
    Mk::wg2::LayoutFrame latest;
    auto trace = main.getWindow()->onLayoutIssue([&](const Mk::wg2::LayoutFrame& frame) { latest = frame; });
    const auto find = [&](std::string_view id) -> const Mk::wg2::LayoutRecord* {
        const Mk::wg2::LayoutRecord* found{};
        for (const auto& record : latest.records) {
            if (!record.path.ends_with(id)) continue;
            if (found) fail(std::format("帧 {} 控件重复 {}", latest.frame, id));
            found = &record;
        }
        return found;
    };
    // 诊断包含父索引。按钮本身合规时，外层列仍可能没有给它留下足够空间。
    const auto verify_record = [&](const Mk::wg2::LayoutRecord& node, std::string_view name) {
        for (auto index = std::size_t(&node - latest.records.data()); index < latest.records.size();
             index = latest.records[index].parent) {
            for (const auto& issue : latest.issues) {
                if (issue.node != index && issue.sibling != index) continue;
                fail(std::format("{} 帧 {} 布局问题 {} {} 差值 {:.2f}×{:.2f}", name, latest.frame,
                    Mk::wg2::layoutIssueName(issue.kind), latest.records[index].path, issue.excess.w, issue.excess.h));
            }
        }
    };
    const auto verify_part = [&](std::string_view id, bool full_text, std::string_view name) {
        const auto* part = find(id);
        if (!part || !part->reported || part->role != Mk::wg2::LayoutRole::Part ||
            !part->submitted || part->clip.w < 1 || part->clip.h < 1 ||
            (full_text && (!part->measured || part->clip.w + 1 < part->measured->w ||
                part->clip.h + 1 < part->measured->h))) {
            fail(std::format("{} 自绘项缺失或被裁剪 {}", name, id));
            return;
        }
        verify_record(*part, name);
    };
    using HitState = Mk::wg2::LayoutHitState;
    const auto hit_state = [](const Mk::wg2::LayoutRecord* node) {
        if (!node) return "缺少记录";
        switch (node->hitState()) {
        case HitState::Available: return "可命中";
        case HitState::Disabled: return "已禁用";
        case HitState::Clipped: return "裁剪至零";
        case HitState::NoSubmissionData: return "无提交数据";
        case HitState::Replayed: return "缓存回放";
        case HitState::Unknown: return "无命中数据";
        }
        return "未知状态";
    };
    const auto verify_disabled = [&](std::string_view id, std::string_view name) {
        const auto* node = find(id);
        if (!node || node->enabled || node->hitState() != HitState::Disabled || node->hit ||
            !node->submitted || node->clip.w < 1 || node->clip.h < 1) {
            fail(std::format("{} 帧 {} {} 应显示为禁用且不可命中，实际 {}", name, latest.frame, id, hit_state(node)));
            return;
        }
        verify_record(*node, name);
    };
    const auto verify_actions = [&](std::initializer_list<std::string_view> ids, std::string_view name,
                                    std::optional<float> height_em = {}) {
        for (const auto id : ids) {
            const auto* node = find(id);
            if (!node || node->hitState() != HitState::Available || node->hit->w < 1 || node->hit->h < 1 ||
                node->hit->w + 1 < node->submitted->w || node->hit->h + 1 < node->submitted->h) {
                fail(std::format("{} 帧 {} 操作不可完整命中 {}（{}）", name, latest.frame, id, hit_state(node)));
                continue;
            }
            verify_record(*node, name);
            if (!node->measured || node->hit->h + 1 < node->measured->h)
                fail(std::format("{} 操作高度不足 {} 实际 {:.1f} 自然 {:.1f}", name, id,
                    node->hit->h, node->measured.value_or(Mk::wg2::Size{}).h));
            // 详情操作行按档位检查上下界。0 表示按钮自身的自然高度。
            if (height_em && node->measured) {
                const float target = *height_em > 0 ? *height_em * node->fontSize : node->measured->h;
                if (std::abs(node->submitted->h - target) > 1 || std::abs(node->hit->h - target) > 1)
                    fail(std::format("{} 操作高度异常 {} 提交 {:.1f} 命中 {:.1f} 目标 {:.1f}",
                        name, id, node->submitted->h, node->hit->h, target));
            }
            for (const auto& peer : latest.records) {
                if (!peer.hit || &peer == node) continue;
                const auto a = *node->hit, b = *peer.hit;
                if (std::min(a.x + a.w, b.x + b.w) - std::max(a.x,b.x) > .5f &&
                    std::min(a.y + a.h, b.y + b.h) - std::max(a.y,b.y) > .5f)
                    fail(std::format("{} 帧 {} 点击冲突 {} {}", name, latest.frame, node->path, peer.path));
            }
        }
    };
    bool show_progress{};
    const auto verify_split = [&](bool library, std::string_view name) {
        const auto* list = find(library ? "/libListCard" : "/resListCard");
        const auto* detail = find(library ? "/libDetailCard" : "/resPreviewCard");
        if (!list || !detail) {
            fail(std::format("{} 帧 {} 缺少列表或详情卡片", name, latest.frame));
            return;
        }
        const auto a = list->allocated, b = detail->allocated;
        const bool horizontal = a.x + a.w <= b.x && std::abs(a.y - b.y) < .5f;
        const bool stacked = a.y + a.h <= b.y && std::abs(a.x - b.x) < .5f;
        if ((!horizontal && !stacked) || a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0)
            fail(std::format("{} 帧 {} 分栏方向或间距错误", name, latest.frame));
        verify_record(*list, name);
        verify_record(*detail, name);
        // 贴边绘制使用子窗取整后可用的边界。检查所有上报项，包含可选的元信息徽章。
        for (const auto& part : latest.records) {
            if (part.reported && part.role == Mk::wg2::LayoutRole::Part) verify_record(part, name);
        }
        const auto* wave = find(library ? "/libWave" : "/resWave");
        if (!wave || !wave->childBounds || wave->childBounds->w < 1 || wave->childBounds->h < 1)
            fail(std::format("{} 波形子窗缺少有效绘制边界", name));
        verify_part(library ? "/libWave/waveform" : "/resWave/waveform", false, name);
        verify_part("/heading", true, name);
        if (library) {
            verify_actions({"/libRescan"}, name);
            verify_actions({"/libPlay", "/libUse", "/libOpenDir"}, name, 1.6f);
            if (const auto* text = find("/libText")) {
                const auto* reference = find("/libText/reference");
                if (!reference || reference->clip.h + 1 < text->fontSize * .88f * 1.45f * 2)
                    fail(std::format("{} 参考台词不足两行", name));
                verify_part("/libText/reference", false, name);
            }
        } else {
            verify_actions({"/resOpenDir", "/resRefresh"}, name);
            verify_actions({"/resPlay", "/resOpenFolder", "/resDelete"}, name, find("/resPath") ? 0.f : 1.6f);
            int info_rows = 0;
            for (const auto& row : latest.records) {
                if (!row.path.ends_with("/resEngine") && !row.path.ends_with("/resRate") &&
                    !row.path.ends_with("/resWhere")) continue;
                if (row.parent >= latest.records.size() ||
                    !latest.records[row.parent].path.ends_with("/resPreviewBody")) continue;
                ++info_rows;
                verify_record(row, name);
                if (!row.measured || std::abs(row.allocated.h - row.measured->h) > 1)
                    fail(std::format("{} 第 {} 条信息行偏离自然高度，分配 {:.1f} 自然 {:.1f}",
                        name, info_rows, row.allocated.h, row.measured.value_or(Mk::wg2::Size{}).h));
            }
            if (info_rows != 3 && (horizontal || info_rows != 0 || name == "resize-800x1040-output"))
                fail(std::format("{} 输出详情应有三条信息行，实际 {}", name, info_rows));
        }
        if (show_progress) {
            const auto* bar = find(library ? "/libProgress" : "/resProgress");
            if (!bar || bar->clip.w < 1 || bar->clip.h < 1)
                fail(std::format("{} 帧 {} 播放进度条不可见", name, latest.frame));
        }
    };
    float narrow_device_width{};
    const auto shot_and_verify = [&](const std::string& name, int width, int height) {
        checks.shot(name);
        checks.action([&, name, width, height] {
            if (name.ends_with("-output") || name.ends_with("-restored")) {
                verify_split(false, name);
                verify_part("/resName/fileName", false, name);
                verify_part("/resMeta/format", false, name);
            }
            if (name.ends_with("-library")) {
                verify_split(true, name);
                const auto* list = find("/libList");
                if (!list || list->clip.h + 1 < list->fontSize * 3.6f)
                    fail(std::format("{} 音色列表不足一行", name));
                verify_part("/libList/voiceRow", false, name);
                verify_part("/libList/voiceName", false, name);
                verify_part("/libList/voiceState", true, name);
                if ((height >= 1000 || width >= 1000) && !find("/libText"))
                    fail(std::format("{} 有足够的详情空间却缺少参考台词", name));
                if (width == 800 && height <= 800 && find("/libText"))
                    fail(std::format("{} 最小档不应显示参考台词", name));
                int filters = 0;
                for (const auto& part : latest.records) {
                    if (!part.path.ends_with("/libChips/filter")) continue;
                    ++filters;
                    verify_record(part, name);
                    if (part.hitState() != HitState::Available || part.hit->w + 1 < part.submitted->w ||
                        part.hit->h + 1 < part.submitted->h) fail("音色筛选按钮命中范围不足");
                }
                if (filters != 2) fail("缺少全部或角色筛选按钮");
            }
            if (name.ends_with("-slice")) {
                verify_actions({"/swPlay"}, name);
                if (auto* speed = find("/swSpeedLabel")) verify_record(*speed, name);
                else fail("缺少切片倍速标签");
            }
            if (name.ends_with("-gsv-training")) {
                verify_actions({"/trainDevice/dpo", "/trainDevice/device", "/trainDevice/amp"}, name);
                verify_disabled("/trainActions/cancel", name);
                for (auto id : {"/trainDevice/device", "/trainDevice/amp"}) {
                    const auto* combo = find(id);
                    if (!combo || !combo->previewFits.value_or(false))
                        fail(std::format("{} 下拉框预览缺失或被截断 {}", name, id));
                }
                // 夹具先在窄窗显示设备短名，再回到宽窗。两种文案都能放下也要确认全文恢复。
                if (const auto* device = find("/trainDevice/device"); device && device->measured) {
                    if (width == 800) narrow_device_width = device->measured->w;
                    if (width == 1600 && (narrow_device_width <= 0 || device->measured->w <= narrow_device_width))
                        fail("训练设备未在窄窗与宽窗之间切换文案");
                }
                for (auto id : {"/kindLabel", "/versionLabel", "/epochsLabel", "/batchLabel", "/saveLabel",
                                "/deviceLabel", "/ampLabel"}) {
                    if (auto* label = find(id)) verify_record(*label, name);
                    else fail(std::format("训练标签缺失 {}", id));
                }
            }
            if (name.ends_with("-studio")) {
                verify_part("/voiceBody/source", false, name);
                verify_part("/voiceBody/character", true, name);
                verify_part("/voiceBody/scene", false, name);
                verify_actions({"/clearText", "/pasteText"}, name);
                const auto* body = find("/voiceBody");
                if (!body || body->clip.h + 1 < body->fontSize * 4.82f)
                    fail("当前音色的参考台词行被裁剪");
                auto* edit = find("/scriptEditInput");
                auto* count = find("/scriptMeta");
                if (!edit || !count || edit->clip.h <= 0 || count->clip.h <= 0 ||
                    edit->clip.y + edit->clip.h > count->clip.y + .5f)
                    fail("台词编辑区域和统计行发生重叠或不可见");
            }
            const auto path = voc::path_join(directory, name + ".bmp");
            if (!bitmap_matches(path, width, height))
                fail(std::format("{} 不是完整的 {}x{} 客户区截图", name, width, height));
        });
    };
    // 每次回调推进一步：按 16×8 像素/帧连续缩小或放大，直至到达 target；width/height 为当前客户区尺寸。
    const auto animate = [&](int target_w, int target_h, const char* label) {
        checks.each(label, 500,
            [&, target_w, target_h, last = Clock::time_point{}]() mutable {
                const auto now = Clock::now();
                if (last != Clock::time_point{}) {
                    const double gap = std::chrono::duration<double, std::milli>(now - last).count();
                    sweep.max_gap_ms = std::max(sweep.max_gap_ms, gap);
                }
                last = now;
                if (!IsWindow(sweep.hwnd)) {
                    fail("缩放过程中窗口句柄失效");
                    return true;
                }
                int next_w = sweep.width, next_h = sweep.height;
                if (next_w < target_w) next_w = std::min(target_w, next_w + 16);
                else if (next_w > target_w) next_w = std::max(target_w, next_w - 16);
                if (next_h < target_h) next_h = std::min(target_h, next_h + 8);
                else if (next_h > target_h) next_h = std::max(target_h, next_h - 8);
                if (next_w == sweep.width && next_h == sweep.height) return true;
                if (!resize_client(sweep.hwnd, next_w, next_h)) {
                    fail(std::format("SetWindowPos 失败：{}x{}（错误 {}）", next_w, next_h, GetLastError()));
                    return true;
                }
                sweep.width = next_w;
                sweep.height = next_h;
                if (!client_is(sweep.hwnd, next_w, next_h)) {
                    fail(std::format("客户区未到达目标尺寸：期望 {}x{}", next_w, next_h));
                    return true;
                }
                ++sweep.animation_frames;
                note_font();
                return next_w == target_w && next_h == target_h;
            });
    };

    checks.action([&] {
        auto* raw = main.getWindow();
        sweep.hwnd = raw ? reinterpret_cast<HWND>(raw->nativeWindowHandle()) : nullptr;
        RECT client{};
        if (!sweep.hwnd || !GetClientRect(sweep.hwnd, &client)) {
            fail("无法读取主窗口客户区");
            return;
        }
        sweep.width = sweep.start_w = client.right - client.left;
        sweep.height = sweep.start_h = client.bottom - client.top;
        if (sweep.width != 1600 || sweep.height != 960)
            fail(std::format("测试夹具初始客户区应为 1600x960，实际 {}x{}", sweep.width, sweep.height));
        note_font();
        main.get()->open(output_tools[0]);
    });
    checks.until("resize output preview", 15, [&] {
        const auto* selected = app.panel<ResultsPage>().selected();
        return selected && app.player.wave_path() == selected->path && app.player.clip().valid();
    });

    // 依据实际布局结果二分定位切换点，避免在自检里再实现一遍分栏和高度公式。
    // 每次调整后等两帧，读取已完成布局的记录。单像素往返与平滑动画分开计数。
    const auto search_field = [&]() -> auto& {
        auto& library = main.get()->panel<LibraryPage>();
        return library.root["libListCard"_id]["libCol"_id]["libSearchRow"_id]["libSearch"_id];
    };
    enum class Boundary { outputWidth, outputHeight, libraryWidth, libraryHeight };
    const auto probe = [&](Boundary boundary, const char* name) {
        const bool library = boundary == Boundary::libraryWidth || boundary == Boundary::libraryHeight;
        const bool height = boundary == Boundary::outputHeight || boundary == Boundary::libraryHeight;
        checks.action([&, library] {
            if (library) {
                search_field().setText("布局");
                Mk::wg2::requestFocus(search_field());
            } else if (auto* current = main.get()->panel<ResultsPage>().current()) {
                current->scroll = 64.f;
                current->restore_scroll = true;
            }
        });
        checks.each(name, 120, [&, library, height, name, lo = 0, hi = 0, next = 0,
            wait = 0, step = -1, selection = std::string{}]() mutable {
            static constexpr int offsets[] = {-1, 0, 1, 0, -1, 0};
            const auto& selected = library ? app.prefs.cfg.selected_voice : app.panel<ResultsPage>().current()->selection;
            if (!hi) {
                selection = selected;
                const auto limits = main.getWindow()->clientSizeLimits();
                lo = height ? limits.requested.height : limits.requested.width;
                hi = height ? (library ? 1040 : sweep.start_h) : sweep.start_w;
                next = (lo + hi) / 2;
            }
            if (wait == 0) {
                const int w = height ? (library ? 800 : sweep.start_w) : next;
                const int h = height ? next : sweep.start_h;
                if (!resize_client(sweep.hwnd, w, h) || !client_is(sweep.hwnd, w, h)) {
                    fail(std::format("{} 调整到 {}×{} 失败", name, w, h));
                    return true;
                }
                wait = 2;
                return false;
            }
            if (--wait) return false;
            note_font();
            const auto* a = find(library ? "/libListCard" : "/resListCard");
            const auto* b = find(library ? "/libDetailCard" : "/resPreviewCard");
            if (!a || !b) { fail(std::format("{} 分栏记录缺失", name)); return true; }
            const bool upper = height ? find(library ? "/libText" : "/resPath") != nullptr :
                a->allocated.x + a->allocated.w <= b->allocated.x;
            verify_split(library, name);
            if (library) {
                if (!Mk::wg2::hasFocus(search_field()) || std::string_view(search_field().c_str()) != "布局")
                    fail(std::format("{} 搜索框焦点或文本丢失", name));
            } else {
                const auto* current = main.get()->panel<ResultsPage>().current();
                if (!current || current->scroll != 64.f) fail(std::format("{} 列表滚动位置丢失", name));
            }
            if (selected.empty() || selection != selected) fail(std::format("{} 选中项丢失", name));
            if (step < 0) {
                if (upper) hi = next;
                else lo = next;
                if (hi - lo > 1) { next = (lo + hi) / 2; return false; }
                step = 0;
            } else {
                if (upper != (offsets[step] >= 0))
                    fail(std::format("{} {}px 切换结果不稳定", name, next));
                if (++step == std::ssize(offsets)) {
                    std::println("[voc] {} boundary {} px, +/-1 round trip", name, hi);
                    return true;
                }
            }
            next = hi + offsets[step];
            return false;
        });
        checks.action([&, library] {
            if (library) search_field().setText("");
            if (!resize_client(sweep.hwnd, sweep.width, sweep.height)) fail("临界尺寸检查后恢复失败");
        });
    };

    // 1) 输出页从宽屏逐帧平滑缩到 800×720，跨过上下分栏断点并逐级截图。
    shot_and_verify("resize-1600x960-output", 1600, 960);
    const std::pair<int, int> shrink_points[] = {
        {1400, 900}, {1240, 850}, {1100, 800}, {1000, 760}, {960, 740},
        {940, 734}, {920, 728}, {900, 724}, {800, 720}
    };
    for (const auto& [width, height] : shrink_points) {
        animate(width, height, "shrink on output page");
        shot_and_verify(std::format("resize-{}x{}-output", width, height), width, height);
    }

    // 2) 800×720 的切片工作台编辑态下逐帧放大，再切到 GSV 训练逐帧缩回窄窗。
    checks.action([&] { main.get()->select_page(screen::Slices); });
    checks.until("resize slice editor", 15, [&] {
        auto& editor = main.get()->panel<SliceWorkbenchPage>();
        return editor.can_edit && editor.project.valid() && !editor.project.cuts.empty();
    });
    shot_and_verify("resize-800x720-slice", 800, 720);
    animate(1000, 760, "grow on slice editor");
    shot_and_verify("resize-1000x760-slice", 1000, 760);

    checks.action([&] { main.get()->open(gsv_tools[2]); });
    shot_and_verify("resize-1000x760-gsv-training", 1000, 760);
    animate(900, 724, "shrink on GSV training");
    shot_and_verify("resize-900x724-gsv-training", 900, 724);
    animate(800, 720, "shrink GSV training to narrow");
    shot_and_verify("resize-800x720-gsv-training", 800, 720);

    // 3) 窄窗的 RVC 训练页逐帧放大回初始尺寸，再切回输出页确认预览与布局恢复。
    checks.action([&] { main.get()->open(rvc_tools[4]); });
    animate(1600, 960, "grow on RVC training");
    shot_and_verify("resize-1600x960-rvc-training", 1600, 960);
    checks.action([&] { main.get()->open(gsv_tools[2]); });
    shot_and_verify("resize-1600x960-gsv-training", 1600, 960);
    checks.action([&] { main.get()->open(output_tools[0]); });
    checks.until("resize restored output preview", 15, [&] {
        const auto* selected = app.panel<ResultsPage>().selected();
        return selected && app.player.wave_path() == selected->path && app.player.clip().valid();
    });
    shot_and_verify("resize-1600x960-restored", 1600, 960);

    probe(Boundary::outputWidth, "output width");
    probe(Boundary::outputHeight, "output height");

    // 单轴变化及选中音色。仅注入播放中的界面状态，不依赖系统音频设备。
    main.getWindow()->onFrame([&] {
        if (show_progress) PlaybackFixture::show(app.player);
    });
    checks.action([&] { show_progress = true; });
    animate(1600, 720, "short output");
    shot_and_verify("resize-1600x720-output", 1600, 720);
    animate(800, 1040, "tall output");
    shot_and_verify("resize-800x1040-output", 800, 1040);
    animate(1600, 960, "restore output");
    checks.action([&] {
        show_progress = false;
        app.player.stop();
        if (app.voices.library.voices.empty()) { fail("缺少音色夹具"); return; }
        if (!app.voices.library.voices.front().usable()) fail("测试音色不可用，无法检查设为当前音色按钮");
        app.voices.select_voice(app.voices.library.voices.front().dir);
        main.get()->select_page(screen::Library);
    });
    checks.until("selected voice", 10, [&] {
        return app.voices.voice() && app.player.wave_path() == path_join(app.voices.voice()->dir, "source.wav") && app.player.clip().valid();
    });
    checks.action([&] { show_progress = true; });
    probe(Boundary::libraryWidth, "library width");
    probe(Boundary::libraryHeight, "library height");
    // 在原有 8px 步长上停留，覆盖波形尚在增长、已达上限和台词重新出现三个区间。
    for (const auto [width,height] : {std::pair{1600,720}, {1100,800}, {1000,760}, {800,720},
                                     {800,744}, {800,760}, {800,784}, {800,800}, {800,1040}}) {
        animate(width, height, "library");
        shot_and_verify(std::format("resize-{}x{}-library", width, height), width, height);
        if (width == 800 && height == 720) {
            checks.action([&] { main.get()->select_page(screen::Studio); });
            shot_and_verify("resize-800x720-studio", width, height);
            checks.action([&] { main.get()->select_page(screen::Library); });
        }
    }
    // 只替换隔离夹具中的内存记录，保留同一选中目录，检查禁用与恢复后的真实命中状态。
    VoiceProfile available;
    checks.action([&] {
        auto& voice = app.voices.library.voices.front();
        available = std::exchange(voice, VoiceProfile{});
        voice.dir = available.dir;
        voice.name = available.name;
        voice.character = available.character;
    });
    checks.action([&] {
        verify_disabled("/libUse", "音色缺少模型");
        app.voices.library.voices.front() = std::move(available);
    });
    checks.action([&] {
        verify_actions({"/libUse"}, "音色恢复可用", 1.6f);
        show_progress = false;
        app.player.stop();
        main.get()->open(output_tools[0]);
    });
    animate(1600, 960, "restore after library");

    // 最小窗口约束：系统拖拽查询到的最小客户区与手动低于下限的 SetWindowPos 都必须被钳制。
    checks.action([&] {
        RECT window{}, client{};
        if (!GetWindowRect(sweep.hwnd, &window) || !GetClientRect(sweep.hwnd, &client)) {
            fail("无法读取最小窗口约束所需的边框尺寸");
            return;
        }
        const int frame_w = (window.right - window.left) - (client.right - client.left);
        const int frame_h = (window.bottom - window.top) - (client.bottom - client.top);
        const float scale = main.getWindow()->fontSize() / 24.f;
        const auto bounds = main.getWindow()->clientSizeLimits();
        const Mk::ClientPixels expected{int(std::ceil(800.f * scale)), int(std::ceil(720.f * scale))};
        if (bounds.requested != expected)
            fail("主窗最小客户区未跟随实际字号");
        const int min_w = std::min(expected.width, bounds.available.width);
        const int min_h = std::min(expected.height, bounds.available.height);
        MINMAXINFO limits{};
        SendMessageW(sweep.hwnd, WM_GETMINMAXINFO, 0, reinterpret_cast<LPARAM>(&limits));
        if (limits.ptMinTrackSize.x - frame_w < min_w || limits.ptMinTrackSize.y - frame_h < min_h) {
            fail(std::format("WM_GETMINMAXINFO 最小客户区不足：{}x{}", limits.ptMinTrackSize.x - frame_w,
                limits.ptMinTrackSize.y - frame_h));
            return;
        }
        if (!resize_client(sweep.hwnd, 700, 600)) {
            fail("低于下限的 SetWindowPos 调用失败");
            return;
        }
        RECT clamped{};
        if (!GetClientRect(sweep.hwnd, &clamped) || clamped.right - clamped.left < min_w ||
            clamped.bottom - clamped.top < min_h)
            fail(std::format("窗口被压缩到最小尺寸以下：{}x{}", clamped.right - clamped.left,
                clamped.bottom - clamped.top));
        if (!resize_client(sweep.hwnd, sweep.start_w, sweep.start_h))
            fail("最小尺寸测试后恢复窗口失败");
    });

    checks.action([&] {
        note_font();
        const double font_drift = std::max(std::abs(sweep.max_font - sweep.base_font),
            std::abs(sweep.min_font - sweep.base_font));
        if (font_drift > 0.05)
            fail(std::format("缩放全过程字号发生漂移：{:.2f}..{:.2f} px（基准 {:.2f}）",
                sweep.min_font, sweep.max_font, sweep.base_font));
        if (sweep.max_gap_ms > 1500.0)
            fail(std::format("逐帧缩放出现长时间停顿：最大帧间隔 {:.1f} ms", sweep.max_gap_ms));
        if (sweep.animation_frames != 434)
            fail(std::format("逐帧动画步数异常：期望 434，实际 {}", sweep.animation_frames));
        if (!client_is(sweep.hwnd, sweep.start_w, sweep.start_h))
            fail(std::format("缩放结束后未恢复初始客户区 {}x{}", sweep.start_w, sweep.start_h));
        std::println("[voc] resize smoothness: {} animated frames, max frame gap {:.2f} ms, font {:.2f}..{:.2f} px",
            sweep.animation_frames, sweep.max_gap_ms, sweep.min_font, sweep.max_font);
    });
    return checks.run() && passed && !sweep.failed;
}

} // namespace

bool run_gui_checks(Mk::WindowRef<Workbench> main, const std::string& directory) {
    auto& app = *main.get();
    if (directory.empty() || !voc::ensure_directory(directory)) {
        std::cerr << "[voc] cannot create GUI screenshot directory\n";
        main.close();
        Mk::engine().run();
        return false;
    }

    GuiChecks checks(main, directory);
    bool passed = true;
    checks.until("catalog", 20, [&] {
        auto* window = main.get();
        return app.catalog_ready() && window && window->ready();
    });
    if (!env_utf8("VOC_GUI_RESIZE_CHECK").empty())
        return run_resize_checks(checks, main, app, directory, passed);
    const float original_scale = app.prefs.cfg.font_scale;
    const float base_font = kDesignFontSize * original_scale * Mk::wg2::dpiScale();
    const float probe_scale = original_scale <= 1.2f ? original_scale * 1.25f : original_scale * 0.8f;
    checks.action([&, base_font] {
        // 窗口夹具覆盖 1240×850、1760×1040 和 800×720；尺寸只影响可用排版空间，
        // 字号必须保持为“设计字号 × 设置页界面缩放 × 当前 DPI”，不能随窗口宽高变化。
        const float actual = main.getWindow()->fontSize();
        if (std::abs(actual - base_font) > 0.05f) {
            std::cerr << "[voc] UI scale follows window size: expected font " << base_font << " px, got " << actual << " px\n";
            passed = false;
        }
    });
    // 关闭窗口尺寸自适应后，设置页的“界面缩放”仍须显式触发整体缩放并在重置后恢复。
    Mk::WindowLayout before_zoom{};
    checks.action([&] { before_zoom = main.getWindow()->layoutState(); app.prefs.cfg.font_scale = probe_scale; });
    checks.until("manual UI scale", 5, [&, probe_font = base_font * probe_scale / original_scale] {
        const float actual = main.getWindow()->fontSize();
        const auto bounds = main.getWindow()->clientSizeLimits();
        const auto size = main.getWindow()->layoutState();
        const float ratio = actual / 24.f;
        return std::abs(actual - probe_font) <= 0.05f &&
            bounds.requested == Mk::ClientPixels{int(std::ceil(800.f * ratio)), int(std::ceil(720.f * ratio))} &&
            size.width >= std::min(bounds.requested.width, bounds.available.width) &&
            size.height >= std::min(bounds.requested.height, bounds.available.height);
    });
    checks.action([&] { app.prefs.cfg.font_scale = original_scale; });
    checks.until("manual UI scale reset", 5, [&, base_font] {
        return std::abs(main.getWindow()->fontSize() - base_font) <= 0.05f;
    });
    // 提高缩放会即时抬高客户区下限，缩放还原后显式恢复夹具尺寸。
    checks.action([&] { main.getWindow()->restoreLayout(before_zoom); });
    checks.until("restore after zoom", 5, [&] {
        const auto size = main.getWindow()->layoutState();
        return size.width == before_zoom.width && size.height == before_zoom.height;
    });
    if (auto manifest = env_utf8("VOC_GUI_ANNOTATION_LIST"); !manifest.empty()) {
        // 在非默认缩放下开窗；同一标注会话还应跟随主窗恢复用户比例。
        checks.action([&] { app.prefs.cfg.font_scale = probe_scale; });
        checks.until("zoom before annotation", 5, [&] {
            return std::abs(main.getWindow()->fontSize() - base_font * probe_scale / original_scale) <= .05f;
        });
        checks.action([&, list = std::move(manifest)] {
            main.get()->panel<GsvPage>().annotation_panel.open_review(list);
            main.get()->select_page(screen::Gsv);
        });
        checks.action([&] { main.get()->select_page(screen::Studio); });
        auto target = [&] { return main.get()->panel<GsvPage>().annotation_panel.editor().preview_handle(); };
        checks.until("annotation preview", 15, [target] { return target() != 0; });
        const auto annotation_scaled = [&] {
            const auto size = main.get()->panel<GsvPage>().annotation_panel.editor().preview_font_size();
            return std::abs(size - main.getWindow()->fontSize()) <= .05f;
        };
        checks.until("annotation initial zoom", 5, annotation_scaled);
        checks.action([&] { app.prefs.cfg.font_scale = original_scale; });
        checks.until("annotation follow zoom", 5, [&, annotation_scaled] {
            return std::abs(main.getWindow()->fontSize() - base_font) <= .05f && annotation_scaled();
        });
        checks.action([&] { main.getWindow()->restoreLayout(before_zoom); });
        checks.shot("annotation", target);
        if (!env_utf8("VOC_GUI_ANNOTATION_EDITS").empty()) {
            checks.until("annotation edits and close guard", 30, [&] {
                return main.get()->panel<GsvPage>().annotation_panel.editor().exercise();
            });
            checks.shot("annotation-confirm", target);
        }
        checks.action([&] { main.get()->panel<GsvPage>().annotation_panel.editor().save_for_check(); });
        checks.until("annotation save", 10, [&] {
            auto* screen = main.get();
            if (!screen || !main.getWindow()) return false;
            auto& panel = screen->panel<GsvPage>().annotation_panel;
            panel.poll_editor();
            return voc::path_exists(panel.saved_manifest()) && !panel.editor().busy();
        });
    }
    if (!env_utf8("VOC_GSV_AUTORUN").empty()) {
        checks.until("GSV", 150, [&] { return app.panel<GsvPage>().synthesis.gsv.done || app.panel<GsvPage>().synthesis.gsv.failed; });
        checks.action([&] { passed = passed && app.panel<GsvPage>().synthesis.gsv.done; });
    }
    if (!env_utf8("VOC_RVC_AUTORUN").empty()) {
        checks.until("RVC", 120, [&] { return app.panel<RvcPage>().conversion().rvc.done || app.panel<RvcPage>().conversion().rvc.failed; });
        checks.action([&] { passed = passed && app.panel<RvcPage>().conversion().rvc.done; });
    }
    if (!env_utf8("VOC_REALTIME_AUTORUN").empty()) {
        checks.until("realtime", 60, [&] { return app.panel<RealtimePage>().service().realtime.ready || app.panel<RealtimePage>().service().realtime.failed; });
        checks.action([&] { passed = passed && app.panel<RealtimePage>().service().realtime.ready; });
    }
    const auto open_editor = [&] { main.get()->select_page(screen::Slices); };
    if (!env_utf8("VOC_SLICE_WORKBENCH_CHECK").empty()) {
        checks.action(open_editor);
        const bool analyze = !env_utf8("VOC_SLICE_WORKBENCH_AUTORUN").empty();
        const auto ready = [&, analyze] {
            const auto& editor = main.get()->panel<SliceWorkbenchPage>();
            return editor.can_edit && editor.project.valid() && !editor.project.cuts.empty() &&
                (!analyze || (app.startup.autorun_started && !editor.was_analyzing));
        };
        checks.until("slice editor", analyze ? 600 : 30, [&, analyze, ready] {
            auto& editor = main.get()->panel<SliceWorkbenchPage>();
            return ready() || !editor.last_error.empty() ||
                (analyze && app.startup.autorun_started && editor.can_edit && !editor.was_analyzing &&
                 !editor.audio_loading && !editor.preprocessing().running && !editor.asr_running);
        });
        checks.action([&, ready] {
            auto& editor = main.get()->panel<SliceWorkbenchPage>();
            if (!editor.project.character.empty() && editor.roles().character() != editor.project.character) {
                std::cerr << "[voc] imported slice role lost its selection\n";
                passed = false;
            }
            if (!ready() || !editor.check_timeline(directory)) {
                std::cerr << "[voc] slice timeline checks failed: " << editor.last_error << '\n';
                main.close();
                return;
            }
            editor["swSheet"_id]["swControls"_id]["swReview"_id]["adjust"_id].onClick();
        });
        checks.shot("slice-adjust");
        checks.action([&] { main.get()->panel<SliceWorkbenchPage>()["swSheet"_id]["swControls"_id]["swEdit"_id]["discard"_id].onClick(); });
    }
    if (!env_utf8("VOC_SLICE_WORKBENCH_EXPORT_DIR").empty()) {
        checks.action(open_editor);
        checks.until("slice export", 20, [&] { return app.startup.export_test_done; });
    }
    int workspace_output = -1;
    const auto content = [&]() -> auto& { return main.get()->window["body"_id]["content"_id]; };
    for (int page = 0; page < screen::Count; ++page) {
        checks.action([&, page] { main.get()->select_page(page); });
        if (page == screen::Results && !env_utf8("VOC_GUI_SELECT_RESULT").empty()) {
            checks.until("output preview", 10, [&] {
                const auto* selected = app.panel<ResultsPage>().selected();
                return selected && app.player.wave_path() == selected->path && app.player.clip().valid();
            });
        }
        checks.shot("page" + std::to_string(page));
        if (page == screen::Results)
            checks.action([&] { workspace_output = content()["book"_id].current.get(); });
    }
    // 在真实页面上编辑控件并切页，检查页簿保留的实例及局部交互状态。
    const auto search = [&]() -> auto& {
        return main.get()->panel<LibraryPage>().root["libListCard"_id]["libCol"_id]["libSearchRow"_id]["libSearch"_id];
    };
    const auto log_auto = [&]() -> auto& {
        return main.get()->panel<LogPage>().ui["logCol"_id]["logHead"_id]["logAuto"_id];
    };
    checks.action([&] { main.get()->select_page(screen::Library); });
    checks.action([&] {
        search().setText("保留搜索词");
        main.get()->select_page(screen::Log);
    });
    checks.action([&] {
        log_auto().onClick();
        main.get()->select_page(screen::Library);
    });
    checks.action([&] {
        if (std::string_view(search().c_str()) != "保留搜索词") {
            std::cerr << "[voc] library search lost on page switch\n";
            passed = false;
        }
        search().setText("");
        main.get()->select_page(screen::Log);
    });
    checks.until("log scroll mode", 5, [&] { return log_auto().label.get() == "手动滚动"; });
    checks.action([&] { log_auto().onClick(); });
    checks.until("log scroll restored", 5, [&] { return log_auto().label.get() == "自动滚动"; });
    checks.action([&] { main.get()->open(output_tools[2]); });
    checks.shot("output-gsv");
    checks.action([&] {
        if (!main.get()->selected(output_tools[2])) passed = false;
        main.get()->select_page(screen::Library);
    });
    checks.action([&] { content()["book"_id].select(workspace_output); });
    checks.until("workspace clears module filter", 5, [&] {
        return main.get()->selected(output_tools[0]);
    });
    checks.action([&] {
        main.get()->open(output_tools[0]);
    });
    for (int tab = 1; tab <= 4; ++tab) {
        checks.action([&, tab] {
            main.get()->open(system_tools[1]);
            main.get()->panel<SettingsPage>()["setTabs"_id].select(tab);
        });
        checks.shot("settings-" + std::to_string(tab));
    }
    checks.action([&] {
        auto& theme = main.get()->window["toolbar"_id]["theme"_id];
        const bool saved = app.prefs.cfg.light_theme;
        const bool dirty = std::exchange(app.prefs.dirty_settings, true);
        theme.onClick();
        if (saved == app.prefs.cfg.light_theme || !app.prefs.dirty_settings) {
            std::cerr << "[voc] changing the theme discarded the dirty marker\n";
            passed = false;
        }
        theme.onClick();
        app.prefs.dirty_settings = dirty;
        main.get()->panel<SettingsPage>()["setTabs"_id].select(0);
    });
    if (!env_utf8("VOC_GUI_OUTPUT_FIXTURE").empty()) {
        checks.action([&] {
            auto& training = app.panel<TrainPage>().ui;
            const auto& cfg = app.prefs.cfg;
            if (training.find("trainFeatureDevices"_id).text.get() != cfg.rvc_train_feature_devices ||
                training.find("trainPitchDevices"_id).text.get() != cfg.rvc_train_pitch_devices ||
                training.find("trainAmpMode"_id).selection() != cfg.rvc_train_amp_mode ||
                training.find("trainGan"_id).checked.get() != &cfg.rvc_train_use_gan) {
                std::cerr << "[voc] training controls do not match the loaded workspace\n";
                passed = false;
            }
            // 同一帧内用内存数据来回切换，不提交音频任务，也不改工作区配置。
            auto& panel = app.panel<RvcPage>().ui.find("rvcTabConvert"_id);
            auto& source = panel.input();
            auto& modes = panel.form()["rvcConvertMode"_id];
            const bool original_mode = source.batch_mode;
            auto single = std::exchange(source.single.input, "one.wav");
            auto batch = std::exchange(source.batch.selected_files, std::vector<std::string>{"two.wav", "three.wav"});
            modes["rvcBatchMode"_id].onClick();
            const bool many = source.batch_mode && source.active().selected_files.size() == 2;
            modes["rvcSingleMode"_id].onClick();
            if (!many || source.batch_mode || source.active().input != "one.wav" || source.batch.selected_files.size() != 2) {
                std::cerr << "[voc] RVC input mode lost its selection\n";
                passed = false;
            }
            source.single.input = std::move(single);
            source.batch.selected_files = std::move(batch);
            source.batch_mode = original_mode;

            auto& gsv = app.panel<GsvPage>();
            auto& version = gsv.parameters()["gsvModeRow"_id]["gsvVersion"_id];
            auto& form = gsv.prepare_panel.ui["prepareScroll"_id]["prepareForm"_id];
            auto& manifest = form["input"_id];
            auto& models = form["models"_id];
            auto saved_path = manifest.override_path;
            auto previous = std::exchange(manifest.defaultPath, [] { return std::string("first.list"); });
            manifest.override_path = "manual.list";
            manifest.defaultPath = [] { return std::string("second.list"); };
            const bool manual = manifest.path() == "manual.list";
            field_ui::reset(manifest).onClick();
            auto original = std::exchange(models.override_path, "custom");
            const bool custom = models.path() == "custom";
            field_ui::reset(models).onClick();
            if (version.current.get() != &app.prefs.cfg.gsv_version || !manual || manifest.path() != "second.list" ||
                !custom || models.path() != app.prefs.cfg.gsv_models) {
                std::cerr << "[voc] GSV control binding or path fallback failed\n";
                passed = false;
            }
            models.override_path = std::move(original);
            manifest.override_path = std::move(saved_path);
            manifest.defaultPath = std::move(previous);
        });
    }
    // 使用工作台的真实导航目标，覆盖共享同一个页面编号的工具。
    for (int index : {2, 3, 5}) {
        checks.action([&, index] { main.get()->open(rvc_tools[index]); });
        checks.shot("rvc-" + std::to_string(rvc_tools[index].view));
    }
    // 路由检查直接调用业务回调，原生下拉框的输入行为由框架用例覆盖。
    checks.action([&] {
        auto& tools = main.get()->window["toolbar"_id]["tools"_id];
        if (tools.count.get() != std::ssize(rvc_tools) || tools.selection() != 5) {
            std::cerr << "[voc] unexpected RVC toolbar selection\n";
            passed = false;
            return;
        }
        tools.index = 6;
        tools.onChange(tools.selection());
    });
    // 模块输出不占用目录项。分别从下拉框、页面链接和顶部按钮进入。
    const auto check_output = [&](Destination route, int source, std::string_view leaf, int tool, int count) {
        checks.action([&, route, source, leaf, tool, count] {
            auto& book = content()["book"_id];
            auto& output = main.get()->module_output();
            auto& tools = main.get()->window["toolbar"_id]["tools"_id];
            const auto& title = output.root["resListCard"_id]["resListCol"_id]["resListHead"_id]["resListTitle"_id];
            const bool bad_route = !main.get()->selected(route) || main.get()->sidebar_page() != source ||
                book.pageCount() != screen::Count || book.currentTitle() != leaf ||
                book.nav().selected.get() != book.current.get() || tools.selection() != tool ||
                tools.count.get() != tool + 1 || !output.current();
            const bool bad_list = !env_utf8("VOC_GUI_OUTPUT_FIXTURE").empty() &&
                (!output.selected() || output.selected()->module != route.filter ||
                 !title.subtitle.get().starts_with(std::to_string(count) + " 个文件") ||
                 !main.get()->window["status"_id]["totals"_id].text.get().ends_with("输出 " + std::to_string(count)));
            if (bad_route || bad_list) {
                std::cerr << "[voc] module output failed: " << route.filter << " / " << book.currentTitle()
                          << " / " << title.subtitle.get() << '\n';
                passed = false;
            }
        });
    };
    checks.shot("module-rvc");
    check_output(rvc_output, screen::Conversion, "变声工具", 6, 1);
    checks.action([&] { main.get()->open(rvc_tools[1]); });
    checks.action([&] { main.get()->window["toolbar"_id]["seventh"_id].onClick(); });
    checks.until("RVC realtime output", 5, [&] {
        return main.get()->selected(rvc_output) && main.get()->sidebar_page() == screen::Realtime &&
               std::string_view(content()["book"_id].currentTitle()) == "实时变声";
    });
    checks.action([&] { main.get()->open(longcat_tools[0]); });
    // 只使用内存夹具。超出多行输入框容量的中文台词必须保留全文，短文本恢复编辑。
    std::string saved_script, large_script;
    const auto script_column = [&]() -> auto& {
        return app.panel<StudioPage>()["studioLeft"_id]["scriptCard"_id]["scriptCol"_id];
    };
    checks.action([&] {
        saved_script = app.prefs.cfg.script;
        while (large_script.size() < std::max<std::size_t>(studio_ui::script_capacity, gsv_ui::text_capacity)) large_script += "中文台词。";
        app.prefs.cfg.script = large_script;
    });
    checks.until("full script preview", 5, [&] {
        auto& col = script_column();
        return app.prefs.cfg.script == large_script &&
            Mk::wg2::widgetChrome(col["fullScript"_id]).shown() &&
            !Mk::wg2::widgetChrome(col["scriptEditInput"_id]).shown() &&
            col["fullScript"_id]["scriptContent"_id].text.get() == large_script;
    });
    checks.action([&] { app.prefs.cfg.script = "恢复编辑"; });
    checks.until("script editing restored", 5, [&] {
        auto& col = script_column();
        return !Mk::wg2::widgetChrome(col["fullScript"_id]).shown() &&
            Mk::wg2::widgetChrome(col["scriptEditInput"_id]).shown() &&
            std::string_view(col["scriptEditInput"_id].c_str()) == "恢复编辑";
    });
    checks.action([&] { app.prefs.cfg.script = std::move(saved_script); });
    checks.action([&] {
        main.get()->panel<StudioPage>()["studioLeft"_id]["recentCard"_id]["recentCol"_id]
            ["recentHead"_id]["allResults"_id].onClick();
    });
    checks.shot("module-longcat");
    check_output(longcat_output, screen::Studio, "声音克隆", 4, 21);
    std::string remembered;
    if (!env_utf8("VOC_GUI_OUTPUT_FIXTURE").empty()) {
        checks.action([&] {
            auto& output = main.get()->module_output();
            const auto clip = std::ranges::find(app.history.results, "clip-7.wav", &ResultItem::name);
            if (!output.current() || clip == app.history.results.end()) {
                passed = false;
                return;
            }
            remembered = clip->path;
            const auto previous = app.player.wave_path();
            PlaybackFixture::show(app.player);
            const auto* workspace = app.panel<ResultsPage>().current();
            const auto workspace_selection = workspace ? workspace->selection : std::string{};
            output.select(remembered);
            if (!workspace || workspace == output.current() || workspace->selection != workspace_selection) {
                std::cerr << "[voc] module selection changed the workspace output list\n";
                passed = false;
            }
            if (previous.empty() || app.player.source() != previous || app.player.wave_path() != remembered ||
                (previous != remembered && app.player.playing(remembered))) {
                std::cerr << "[voc] changing selection changed the playing file\n";
                passed = false;
            }
            app.player.stop();
            output.current()->scroll = 64.f;
            output.current()->restore_scroll = true;
        });
    }
    std::string saved_gsv;
    auto gsv_editor = [&]() -> auto& {
        return app.panel<GsvPage>().text_editor_["gsvTextEditorCol"_id];
    };
    checks.action([&] {
        main.get()->open(gsv_tools[0]);
        app.panel<GsvPage>().synth_tab_ = 1;
        saved_gsv = std::exchange(app.prefs.cfg.gsv_text, large_script);
    });
    checks.until("GSV full text preview", 5, [&] {
        auto& col = gsv_editor();
        return app.prefs.cfg.gsv_text == large_script &&
            Mk::wg2::widgetChrome(col["fullText"_id]).shown() &&
            !Mk::wg2::widgetChrome(col["gsvTextEditorInput"_id]).shown() &&
            col["fullText"_id]["textContent"_id].text.get() == large_script;
    });
    checks.action([&] { app.prefs.cfg.gsv_text = "恢复编辑"; });
    checks.until("GSV editing restored", 5, [&] {
        auto& col = gsv_editor();
        return !Mk::wg2::widgetChrome(col["fullText"_id]).shown() &&
            Mk::wg2::widgetChrome(col["gsvTextEditorInput"_id]).shown() &&
            std::string_view(col["gsvTextEditorInput"_id].c_str()) == "恢复编辑";
    });
    checks.action([&] {
        app.prefs.cfg.gsv_text = std::move(saved_gsv);
        app.panel<GsvPage>().synth_tab_ = 0;
    });
    checks.action([&] { main.get()->window["toolbar"_id]["fourth"_id].onClick(); });
    checks.shot("module-gsv");
    check_output(gsv_output, screen::Gsv, "语音工作台", 3, 1);
    checks.action([&] { main.get()->open(longcat_tools[1]); });
    checks.action([&] { main.get()->window["toolbar"_id]["fifth"_id].onClick(); });
    checks.until("LongCat output restoration", 5, [&, submitted = false]() mutable {
        auto* state = main.get()->module_output().current();
        if (!main.get()->selected(longcat_output) || main.get()->sidebar_page() != screen::Library) return false;
        if (remembered.empty()) return true;
        // 等列表提交恢复请求，再等一帧读回 MKUI 已应用的位置。
        if (!state || state->restore_scroll || !std::exchange(submitted, true)) return false;
        return state->scroll == 64.f && state->selection == remembered;
    });
    checks.action([&] { content()["book"_id].select(workspace_output); });
    checks.until("workspace output from sidebar", 5, [&] {
        return main.get()->selected(output_tools[0]) && content()["book"_id].current.get() == workspace_output;
    });
    for (int tool = 0; tool <= static_cast<int>(GsvPage::DataTool::Prepare); ++tool) {
        checks.action([&, tool] {
            main.get()->open(gsv_tools[1]);
            main.get()->panel<GsvPage>().data_tool = static_cast<GsvPage::DataTool>(tool);
        });
        checks.shot("gsv-data-" + std::to_string(tool));
    }
    checks.action([&] { main.get()->open(gsv_tools[2]); });
    checks.shot("gsv-training");
    checks.action([&] { main.get()->select_page(screen::Studio); main.get()->panel<StudioPage>().compact_view = 1; });
    checks.shot("page0-controls");
    // 部署样例故意只建空的龙猫模型目录。缺文件时应能直接进入对应的设置页。
    if (!env_utf8("VOC_GUI_SELECT_RESULT").empty()) {
        checks.action([&] {
            auto& studio = main.get()->panel<StudioPage>();
            auto& load = studio["studioRight"_id]["runCard"_id]["runCol"_id]["modelRow"_id]["modelLoad"_id];
            if (load.label.get() != "模型设置") {
                std::cerr << "[voc] missing model action unavailable\n";
                passed = false;
                return;
            }
            load.onClick();
        });
        checks.action([&] {
            auto& tabs = main.get()->panel<SettingsPage>()["setTabs"_id];
            if (main.get()->current_page() != screen::Settings || tabs.active.get() != 1) {
                std::cerr << "[voc] model settings route failed\n";
                passed = false;
            }
            tabs.select(0);
            main.get()->open(longcat_tools[0]);
        });
    }
    checks.action([&] {
        main.get()->panel<StudioPage>()["studioRight"_id]["studioControls"_id].select(1);
    });
    checks.shot("studio-output");
    checks.action([&] {
        main.get()->panel<StudioPage>()["studioRight"_id]["studioControls"_id].select(0);
        main.get()->panel<StudioPage>().compact_view = 0;
        app.prefs.cfg.light_theme = true;
    });
    checks.shot("page0-light");
    checks.action([&] { main.get()->select_page(screen::Settings); });
    checks.shot("page4-light");
    checks.action([&] {
        app.prefs.cfg.light_theme = false;
        main.get()->select_page(screen::Studio);
        main.get()->show_help();
    });
    checks.shot("help");
    checks.action([&] {
        auto& help = main.get()->window["body"_id]["notices"_id].help;
        if (!help.alive || help.open) {
            std::cerr << "[voc] shortcut popup did not consume the open request\n";
            passed = false;
        }
    });
    return checks.run() && passed;
}

} // namespace voc::ui
