#include "ui/pages.h"

#include <windows.h>
#include <shellapi.h>

#include "core/fsutil.h"
#include "core/text.h"
#include "tools/vocsp/gpu_whisper.h"
#include "ui/dialog_service.h"
#include "ui/theme.h"
#include "ui/widgets.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

// 设置页：mkui(wg2) 控件树实现，按功能分成 6 个页签（新版静态 TabBar）：
//   常规（路径 + 模型）/ 生成 / 声音切片 / 外观 / 关于。
// 设计原则：
//   - 每个可改项都有白话标签 + 一句说明（第二行灰色小字），专业参数收进「高级」折叠；
//   - 同一配置只在本页可改：音色工厂页只留目录 + 预设 + 开始，工作台保留高频项；
//   - 数值控件绑定 float/int 镜像（cfg 里是 double），onChange 回写 cfg 并标 dirty。
// Card 没有 at()：先取 Card 再经 card.child 进入内部 VBox。

namespace voc::ui {

using namespace Mk::wg2;

namespace {

// ============================ 按钮样式（与工作台页保持一致） ============================

WidgetStyle style_ghost(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.hovered = p.hover;
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.border = Vec4(0.0f, 0.0f, 0.0f, 0.0f);
	s.borderSize = 0.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

WidgetStyle style_secondary(const Palette& p, float fs) {
	WidgetStyle s;
	s.background = p.card_alt;
	s.hovered = Vec4(1.0f, 1.0f, 1.0f, 0.10f);
	s.active = Vec4(1.0f, 1.0f, 1.0f, 0.13f);
	s.border = p.border;
	s.borderSize = 1.0f;
	s.text = p.text_muted;
	s.rounding = fs * 0.42f;
	return s;
}

// 分段式开关（预设 / 主题 / 引擎）：选中用强调色软底
WidgetStyle style_toggle(const Palette& p, float fs, bool active) {
	WidgetStyle s = style_secondary(p, fs);
	if (!active) return s;
	s.background = p.accent_soft;
	s.hovered = p.accent_soft;
	s.active = p.accent_soft;
	s.border = Vec4(p.accent.x, p.accent.y, p.accent.z, 0.55f);
	s.text = p.accent;
	return s;
}

template<class W>
void set_text_color(W& w, const Vec4& color) {
	styleOf(w).text = color;
}

// Combo 需要稳定生命周期的字符串表（AppConfig::encoder_label 返回静态字面量）
const char* const kEncoderItems[2] = {AppConfig::encoder_label(0), AppConfig::encoder_label(1)};

// —— 模型卡文案 ——

std::string package_text(const ModelStatus& st) {
	if (st.package.empty()) return "（未找到 dit_lt*_pkg 模型包）";
	std::string text = st.package;
	if (st.lt > 0 || st.tl > 0) text += " · LT=" + std::to_string(st.lt) + " TL=" + std::to_string(st.tl);
	return text;
}

std::string format_size_compact(std::uint64_t bytes) {
	char buf[48];
	constexpr std::uint64_t kKb = 1024ull;
	constexpr std::uint64_t kMb = kKb * 1024ull;
	constexpr std::uint64_t kGb = kMb * 1024ull;
	if (bytes >= kGb) std::snprintf(buf, sizeof(buf), "%.1f GB", static_cast<double>(bytes) / static_cast<double>(kGb));
	else if (bytes >= kMb) std::snprintf(buf, sizeof(buf), "%.0f MB", static_cast<double>(bytes) / static_cast<double>(kMb));
	else if (bytes >= kKb) std::snprintf(buf, sizeof(buf), "%.0f KB", static_cast<double>(bytes) / static_cast<double>(kKb));
	else std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
	return buf;
}

std::string file_status_text(const ModelFileInfo& info) {
	if (info.present) return info.bytes > 0 ? "已就绪 · " + format_size_compact(info.bytes) : "已就绪";
	return info.required ? "缺失" : "缺失（可选）";
}

Vec4 file_status_color(const ModelFileInfo& info, const Palette& p) {
	if (info.present) return p.success;
	return info.required ? p.danger : p.text_dim;
}

std::string issues_text(const ModelStatus& st) {
	std::string text;
	for (const std::string& issue : st.issues) {
		if (!text.empty()) text += "；";
		text += issue;
	}
	return text;
}

// ============================ 模型加载卡：区块状态 ============================

std::string first_file_in(const std::string& dir, std::string_view extension) {
	for (const DirEntry& entry : list_directory(dir)) {
		if (entry.directory) continue;
		if (path_extension(entry.name) != extension) continue;
		return entry.path;
	}
	return {};
}

std::string first_subdir_in(const std::string& dir, std::string_view prefix, std::string_view suffix) {
	for (const DirEntry& entry : list_directory(dir)) {
		if (!entry.directory) continue;
		if (!prefix.empty() && entry.name.rfind(prefix, 0) != 0) continue;
		if (!suffix.empty()) {
			if (entry.name.size() < suffix.size()) continue;
			if (entry.name.compare(entry.name.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
		}
		return entry.path;
	}
	return {};
}

ModelFileInfo file_block_in(const std::string& dir, const char* name, const char* display_name, bool required) {
	ModelFileInfo info;
	info.name = display_name != nullptr ? display_name : name;
	info.required = required;
	const std::string path = path_join(dir, name);
	info.present = path_exists(path);
	info.bytes = info.present ? file_size(path) : 0;
	return info;
}

ModelFileInfo file_block(const std::string& path, const char* display_name, bool required) {
	ModelFileInfo info;
	info.name = display_name;
	info.required = required;
	info.present = !path.empty() && path_exists(path);
	info.bytes = info.present ? file_size(path) : 0;
	return info;
}

ModelFileInfo dir_block(const std::string& dir, const char* display_name, bool required) {
	ModelFileInfo info;
	info.name = display_name;
	info.required = required;
	info.present = !dir.empty() && is_directory(dir);
	return info;
}

std::vector<ModelFileInfo> longcat_blocks(const AppConfig& cfg) {
	return {
		file_block_in(cfg.models_dir, "text_encoder.pt", "text_encoder.pt", true),
		file_block_in(cfg.models_dir, "vae_encoder.pt", "vae_encoder.pt", true),
		file_block_in(cfg.models_dir, "vae_decoder.pt", "vae_decoder.pt", true),
		dir_block(first_subdir_in(cfg.models_dir, "dit_", "_pkg"), "DiT 模型包（dit_*_pkg）", true),
		file_block_in(cfg.models_dir, "umt5_spiece.model", "umt5_spiece.model", true),
	};
}

std::vector<ModelFileInfo> gsv_blocks(const AppConfig& cfg) {
	return {
		file_block_in(cfg.gsv_models, "ssl.pt", "ssl.pt（HuBERT 语义）", true),
		file_block_in(cfg.gsv_models, "bert.pt", "bert.pt（BERT 文本）", true),
		file_block_in(cfg.gsv_models, "cfm.pt", "cfm.pt（扩散 CFM）", true),
		file_block_in(cfg.gsv_models, "vocoder.pt", "vocoder.pt（声码器）", true),
		file_block_in(cfg.gsv_models, "vq.pt", "vq.pt（VQ 语义）", true),
		file_block_in(cfg.gsv_models, "t2s.pt", "t2s.pt（T2S 声学）", true),
	};
}

std::vector<ModelFileInfo> rvc_blocks(const AppConfig& cfg) {
	const std::string assets = cfg.rvc_root.empty() ? std::string{} : path_join(cfg.rvc_root, "assets");
	std::string rmvpe = first_file_in(path_join(assets, "rmvpe"), ".pt");
	if (rmvpe.empty()) rmvpe = first_file_in(path_join(assets, "rmvpe"), ".onnx");
	return {
		file_block_in(path_join(assets, "hubert_base"), "pytorch_model.bin", "hubert_base/pytorch_model.bin", true),
		file_block(rmvpe, "rmvpe 音高模型", true),
		dir_block(path_join(assets, "weights"), "底模/权重目录 assets/weights", true),
		file_block(cfg.rvc_model, "推理权重（.pth）", true),
	};
}

std::string model_path_text(const std::string& current, const std::string& auto_value) {
	if (!current.empty()) return current + (current == auto_value ? "  （自动）" : "");
	if (!auto_value.empty()) return auto_value + "  （自动，未写入设置）";
	return "（未找到，请手动指定）";
}

} // namespace

// ============================ 构造：静态绑定（文案 / 回调 / 指针） ============================

void SettingsPage::draw_device_matrix(const Rect& area) {
    const float fs = metrics::fontSize();
    const Palette& p = pal();
    Canvas dl = Canvas::window();
    dl.rectFilled(area, rgba(p.card_alt, 0.25f), fs * 0.35f);

    struct Row {
        std::string name;
        std::string detail;
        std::vector<std::string> options;
        int current = 0;
        std::function<void(int)> on_pick;
        bool fixed = false;
        std::string fixed_text;
        bool section = false;
    };

    const auto file_state = [](const std::string& path) {
        if (path.empty()) return std::string("未设置");
        if (!path_exists(path)) return std::string("缺失");
        if (is_directory(path)) return std::string("目录存在");
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(to_path(path), ec);
        return ec ? std::string("存在") : (std::string("就绪 · ") + format_bytes(bytes));
    };
    const auto path_detail = [&](const std::string& name, const std::string& path) {
        return name + "  " + path + "  [" + file_state(path) + "]";
    };
    auto& cfg = app->cfg;
    std::vector<Row> rows;
    auto add_section = [&](std::string title) {
        Row row;
        row.section = true;
        row.name = std::move(title);
        rows.push_back(std::move(row));
    };
    auto add_fixed = [&](std::string name, std::string detail, std::string fixed_text = "CPU（固定）") {
        Row row;
        row.name = std::move(name);
        row.detail = std::move(detail);
        row.fixed = true;
        row.fixed_text = std::move(fixed_text);
        rows.push_back(std::move(row));
    };
    auto add_choice = [&](std::string name, std::string detail, std::vector<std::string> options,
                          int current, std::function<void(int)> on_pick) {
        Row row;
        row.name = std::move(name);
        row.detail = std::move(detail);
        row.options = std::move(options);
        row.current = current;
        row.on_pick = std::move(on_pick);
        rows.push_back(std::move(row));
    };

    add_section("龙猫（默认 CPU）");
    add_fixed("文本编码器 UMT5", path_detail("text_encoder.pt", path_join(cfg.models_dir, "text_encoder.pt")));
    add_fixed("VAE 编码/解码", path_detail("vae_decoder.pt", path_join(cfg.models_dir, "vae_decoder.pt")));
    add_fixed("DiT 扩散", "3.5B AOT CPU（GPU 1B 实验模块已移除）", "CPU（固定）");

    add_section("GSV / GPT-SoVITS");
    add_choice("T2S + CFM + vocoder", path_detail("gsv_models", cfg.gsv_models), {"CPU", "CUDA"}, cfg.gsv_device,
        [this](int choice) {
            app->cfg.gsv_device = choice == 1 ? 1 : 0;
            app->dirty_settings = true;
            app->toast(app->cfg.gsv_device == 1 ? "GSV：CUDA（需 GPU 版 gsv_cpp）" : "GSV：CPU");
        });
    add_fixed("BERT / frontend", path_detail("gsv_frontend", cfg.gsv_frontend), "跟随 GSV");
    add_choice("UVR5 人声分离", path_detail("uvr_models", cfg.gsv_uvr), {"CPU", "CUDA", "自动"},
        std::clamp(app->cfg.uvr_device, 0, 2), [this](int choice) {
            app->cfg.uvr_device = choice;
            app->dirty_settings = true;
            app->toast(choice == 2 ? "UVR5：自动（GPU 优先，失败回退 CPU）" : (choice == 1 ? "UVR5：CUDA" : "UVR5：CPU"));
        });
    std::string denoise_weight;
    {
        std::vector<std::string> candidates;
        candidates.push_back(path_join(path_join(path_join(exe_directory(), "models"), "gsv"), "denoise/pytorch_model.bin"));
        candidates.push_back(path_join(path_join(path_join(path_join(exe_directory(), ".."), "models"), "gsv"), "denoise/pytorch_model.bin"));
        candidates.push_back(path_join(path_join(path_join(cfg.gsv_root, "out/models"), "denoise"), "pytorch_model.bin"));
        candidates.push_back(path_join(path_join(path_join(path_parent(cfg.gsv_root), "GPT-SoVITS/tools/denoise-model"),
            "speech_frcrn_ans_cirm_16k"), "pytorch_model.bin"));
        for (const std::string& candidate : candidates) {
            if (path_exists(candidate)) { denoise_weight = candidate; break; }
        }
        if (denoise_weight.empty()) denoise_weight = candidates.front();
    }
    add_choice("FRCRN 降噪", path_detail("weights", denoise_weight), {"CPU", "CUDA", "自动"},
        std::clamp(app->cfg.denoise_device, 0, 2), [this](int choice) {
            app->cfg.denoise_device = choice;
            app->dirty_settings = true;
            app->toast(choice == 2 ? "FRCRN：自动（GPU 优先，失败回退 CPU）" : (choice == 1 ? "FRCRN：CUDA" : "FRCRN：CPU"));
        });

    add_section("RVC");
    add_choice("离线变声（rvc_gpu.dll）", "包 " + cfg.rvc_root + "  · 模型 " + cfg.rvc_model,
        {"CPU", "CUDA", "自动"}, std::clamp(cfg.rvc_device, 0, 2), [this](int choice) {
            app->cfg.rvc_device = choice;
            app->dirty_settings = true;
            app->toast(choice == 2 ? "RVC：自动（GPU 模块优先，失败回退 CPU）" : (choice == 1 ? "RVC：CUDA 模块" : "RVC：CPU"));
        });
    add_choice("实时变声（rvc_realtime_gpu.dll）", "WASAPI 双工 + 实时引擎", {"CPU", "CUDA", "自动"},
        std::clamp(cfg.rvc_device, 0, 2), [this](int choice) {
            app->cfg.rvc_device = choice;
            app->dirty_settings = true;
            app->toast(choice == 2 ? "实时变声：自动（GPU 模块优先，失败回退 CPU）" : (choice == 1 ? "实时变声：CUDA 模块" : "实时变声：CPU"));
        });
    add_choice("训练（rvc_train_gpu.dll）", "数据/特征/训练/索引完整链路", {"CPU", "CUDA"},
        cfg.rvc_train_device == 0 ? 0 : 1, [this](int choice) {
            app->cfg.rvc_train_device = choice;
            app->dirty_settings = true;
            app->toast(choice == 1 ? "RVC 训练：CUDA 模块优先，失败回退 CPU" : "RVC 训练：CPU");
        });

    add_section("ASR");
    add_choice("Whisper 语音识别", path_detail("whisper", cfg.whisper_model), {"CPU", "GPU"},
        cfg.asr_gpu ? 1 : 0, [this](int choice) {
            app->cfg.asr_gpu = choice == 1;
            app->dirty_settings = true;
            app->toast(app->cfg.asr_gpu ? "Whisper：GPU（失败自动回退 CPU）" : "Whisper：CPU");
        });
    add_fixed("Silero VAD", path_detail("vad", cfg.vad_model));
    add_fixed("CTC 边界精修", path_detail("ctc", cfg.ctc_model));

    // 布局与滚动
    const float row_h = fs * 2.75f;
    const float section_h = fs * 1.9f;
    float content_h = fs * 0.4f;
    for (const Row& row : rows) content_h += row.section ? section_h : row_h;
    const float max_scroll = std::max(0.0f, content_h - area.h);
    const Vec2 mouse = metrics::mousePos();
    if (mouse.x >= area.x && mouse.x <= area.x + area.w && mouse.y >= area.y && mouse.y <= area.y + area.h) {
        device_scroll = std::clamp(device_scroll - metrics::mouseWheel() * row_h * 2.0f, 0.0f, max_scroll);
    }
    dl.pushClip(area);
    float y = area.y + fs * 0.2f - device_scroll;
    int row_index = 0;
    for (Row& row : rows) {
        if (row.section) {
            if (y + section_h > area.y && y < area.y + area.h) {
                dl.text(Vec2{area.x + fs * 0.35f, y + fs * 0.35f}, row.name, rgba(p.accent), fs * 0.78f);
                dl.line(Vec2{area.x + fs * 0.35f, y + section_h - fs * 0.18f},
                    Vec2{area.x + area.w - fs * 0.35f, y + section_h - fs * 0.18f}, rgba(p.border, 0.55f), 1.0f);
            }
            y += section_h;
            continue;
        }
        if (y + row_h > area.y && y < area.y + area.h) {
            const Rect row_rect{area.x, y, area.w, row_h};
            if (row_index % 2 == 0) dl.rectFilled(row_rect, rgba(p.hover, 0.18f), fs * 0.2f);
            dl.text(Vec2{area.x + fs * 0.55f, y + fs * 0.22f}, row.name, rgba(p.text), fs * 0.82f);
            dl.text(Vec2{area.x + fs * 0.55f, y + fs * 1.22f}, detail::ellipsize(row.detail, area.w * 0.58f), rgba(p.text_dim), fs * 0.62f);

            const float pill_h = fs * 1.55f;
            const float pill_y = y + (row_h - pill_h) * 0.5f;
            if (row.fixed) {
                dl.text(Vec2{area.x + area.w - fs * 6.0f, pill_y + fs * 0.18f}, row.fixed_text, rgba(p.text_muted), fs * 0.7f);
            } else {
                float total_w = 0.0f;
                std::vector<float> widths;
                for (const std::string& option : row.options) {
                    const float w = std::max(fs * 2.6f, metrics::textSizeAt(fs * 0.7f, option).x + fs * 1.1f);
                    widths.push_back(w);
                    total_w += w + fs * 0.25f;
                }
                float x = area.x + area.w - total_w - fs * 0.35f;
                for (std::size_t i = 0; i < row.options.size(); ++i) {
                    const Rect pill{x, pill_y, widths[i], pill_h};
                    const bool active = static_cast<int>(i) == row.current;
                    dl.rectFilled(pill, active ? rgba(p.accent_soft) : rgba(p.hover, 0.75f), pill_h * 0.45f);
                    if (active) dl.rect(pill, rgba(p.accent, 0.55f), pill_h * 0.45f, 1.0f);
                    dl.text(Vec2{x + (widths[i] - metrics::textSizeAt(fs * 0.7f, row.options[i]).x) * 0.5f,
                        pill_y + (pill_h - fs * 0.7f) * 0.5f}, row.options[i],
                        rgba(active ? p.accent : p.text_muted), fs * 0.7f);
                    if (const auto hit = hitTest(50000 + row_index * 10 + static_cast<int>(i), "##devChoice", pill);
                        hit.pressed && row.on_pick) {
                        row.on_pick(static_cast<int>(i));
                    }
                    x += widths[i] + fs * 0.25f;
                }
            }
        }
        y += row_h;
        ++row_index;
    }
    dl.popClip();
}

SettingsPage::SettingsPage(App& a) : app(&a) {
	const float fs = metrics::fontSize();

	// 数值镜像初始化（cfg 是 double，控件要 float/int）
	scale_percent = a.cfg.font_scale * 100.0f;
	min_conf = static_cast<float>(a.cfg.min_confidence * 100.0);
	vad_pad = static_cast<float>(a.cfg.vad_padding);
	vad_gap = static_cast<float>(a.cfg.vad_min_gap);
	vad_min = static_cast<float>(a.cfg.vad_min_speech);
	encoder_index = a.cfg.encoder;

	root.marginX = 0.0f;
	root.marginY = 0.0f;
	root.spacing = fs * 0.55f;

	auto& tabs = root.at<Id("setTabs")>();
	tabs.idname = "vocSettingsTabs";
	tabs.at<Id("tabGenerate")>().open = &show_generate_tab;   // 隐藏重复的「生成」页，参数在声音克隆页
	tabs.at<Id("tabGeneral")>().title = "常规";
	tabs.at<Id("tabGenerate")>().title = "生成";
	tabs.at<Id("tabSlice")>().title = "声音切片";
	tabs.at<Id("tabLook")>().title = "外观";
	tabs.at<Id("tabAbout")>().title = "关于";

	// ---------------------------- 常规：路径 ----------------------------
	{
		auto& card = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("pathsCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.5f;

		auto& head = col.at<Id("pathsHead")>();
		head.title = "路径";
		head.subtitle = "工作区、音色库与输出位置";

		auto& rowRoot = col.at<Id("rowRoot")>();
		rowRoot.label = "工作区";
		rowRoot.compact = true;
		rowRoot.valueFn = [&a] { return a.cfg.root.empty() ? std::string("（未设置）") : a.cfg.root; };
		rowRoot.onOpen = [&a] { a.open_path(a.cfg.root); };
		rowRoot.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.root = path;
				a.toast("工作区已更新");
			}, "选择工作区根目录");
		};

		auto& rowVoices = col.at<Id("rowVoices")>();
		rowVoices.label = "音色库";
		rowVoices.compact = true;
		rowVoices.valueFn = [&a] {
			return a.cfg.voices_dir.empty() ? std::string("（未设置）") : a.cfg.voices_dir;
		};
		rowVoices.onOpen = [&a] { a.open_path(a.cfg.voices_dir); };
		rowVoices.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.voices_dir = path;
				a.toast("音色库已更新");
				a.rescan_library();
			}, "选择音色库目录");
		};

		auto& rowOut = col.at<Id("rowOut")>();
		rowOut.label = "生成结果目录";
		rowOut.compact = true;
		rowOut.valueFn = [&a] {
			return a.cfg.output_dir.empty() ? std::string("（未设置）") : a.cfg.output_dir;
		};
		rowOut.onOpen = [&a] { a.open_path(a.cfg.output_dir); };
		rowOut.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.output_dir = path;
				a.toast("生成结果目录已更新");
				a.rescan_results();
			}, "选择生成结果目录");
		};

		auto& rowCfg = col.at<Id("rowCfg")>();
		rowCfg.label = "设置文件";
		rowCfg.compact = true;
		rowCfg.valueFn = [&a] { return a.cfg.settings_path(); };
		rowCfg.onOpen = [&a] { a.open_path(a.cfg.settings_path()); };
		rowCfg.showBrowse = false;

		setStretch(col.at<Id("pathsFill")>(), 1.0f);
		setStretch(col.at<Id("pathsActions"), Id("actionsGrow")>(), 1.0f);

		auto& save = col.at<Id("pathsActions"), Id("save")>();
		save.label = "保存设置";
		save.onClick = [&a] {
			a.save_settings();
			a.toast("设置已保存到 " + a.cfg.settings_path());
		};
		auto& rescan = col.at<Id("pathsActions"), Id("rescan")>();
		rescan.label = "重新扫描";
		rescan.onClick = [&a] {
			a.rescan_library();
			a.rescan_results();
			a.toast("音色库与生成记录已重新扫描");
		};

		auto& tip = col.at<Id("pathsTip")>();
		tip.text = "改完路径后点「保存设置」，下次启动自动生效。";
		tip.textColor = mk::Col::TextDisabled;
	}

	// ---------------------------- 常规：模型 ----------------------------
	{
		auto& card = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("modelsCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.3f;

		auto& head = col.at<Id("modelsHead")>();
		head.title = "生成模型";
		head.subtitle = "本地模型文件与加载状态";

		auto& dir = col.at<Id("rowModelDir")>();
		dir.label = "模型目录";
		dir.compact = true;
		dir.valueFn = [&a] {
			return a.cfg.models_dir.empty() ? std::string("（未设置）") : a.cfg.models_dir;
		};
		dir.onOpen = [&a] { a.open_path(a.cfg.models_dir); };
		dir.onBrowse = [&a] {
			dialogs().pick_folder([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.models_dir = path;
				a.invalidate_engine("模型目录已修改");
				a.toast("模型目录已更新");
			}, "选择模型目录");
		};

		col.at<Id("modelsFiles")>().spacing = fs * 0.16f;
		col.at<Id("modelsActions"), Id("modelsIssues")>().text = "模型文件齐全";

		setStretch(col.at<Id("modelsFill")>(), 1.0f);

		auto& bar = col.at<Id("modelsBar")>();
		bar.fractionFn = [this] { return app ? app->engine.progress : 0.0f; };
		// 高度不压：走默认 frame height（≈1.3em）。ImGui 的 ProgressBar 会自动画「0%」百分比文字，
		// 条高 < 1em 时文字上下都会被矩形裁掉（0.7em 时上下各裁约 4px，数字只剩半截）。

		auto& actions = col.at<Id("modelsActions")>();
		actions.spacing = fs * 0.4f;
		setStretch(actions.at<Id("modelActionsGrow")>(), 1.0f);

		auto& rescanBtn = actions.at<Id("modelRescan")>();
		rescanBtn.label = "重新扫描";
		rescanBtn.onClick = [this] {
			if (!app) return;
			model = app->model_status();
			model_valid = true;
			model_tick = 0;
			model_dir = app->cfg.models_dir;
			model_encoder = app->cfg.encoder;
			model_engine = app->engine.state;
			app->toast("已重新扫描模型目录");
		};

		auto& loadBtn = actions.at<Id("modelLoad")>();
		loadBtn.label = "加载模型";
		loadBtn.onClick = [&a] {
			if (a.engine.loading()) return;
			if (a.engine.ready()) a.reload_engine();
			else a.load_engine();
		};

		auto& unloadBtn = actions.at<Id("modelUnload")>();
		unloadBtn.label = "卸载模型";
		unloadBtn.onClick = [&a] { a.unload_engine(); };
	}

	// ---------------------------- 模型加载（龙猫 / GSV / RVC） ----------------------------
	{
		tabs.at<Id("tabModel")>().title = "模型";

		auto& card = tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelScroll"), Id("tabModelCol"),
			Id("modelLoadCard")>();
		auto& col = card.child;

		auto& head = col.at<Id("modelLoadHead")>();
		head.title = "模型加载";
		head.subtitle = "默认在程序目录的 models 文件夹自动搜索；也可手动指定";

		auto& intro = col.at<Id("modelLoadIntro")>();
		intro.text = "自动：先找 voc.exe 同目录的 models\\<模块>\\...（龙猫 / GSV / RVC / ASR），"
			"找不到时回退旧工作区路径；手动指定后若路径失效，启动时会自动回退。改完点「保存设置」。";
		intro.textColor = mk::Col::TextDisabled;

		col.at<Id("mlLongcatHead"), Id("mlLongcatTitle")>().text = "龙猫（LongCat）";
		col.at<Id("mlLongcatHead"), Id("mlLongcatTitle")>().textColor = mk::Col::TextDisabled;
		col.at<Id("mlGsvHead"), Id("mlGsvTitle")>().text = "GSV（GPT-SoVITS）";
		col.at<Id("mlGsvHead"), Id("mlGsvTitle")>().textColor = mk::Col::TextDisabled;
		col.at<Id("mlRvcHead"), Id("mlRvcTitle")>().text = "RVC";
		col.at<Id("mlRvcHead"), Id("mlRvcTitle")>().textColor = mk::Col::TextDisabled;
		col.at<Id("modelLoadNote")>().text = "区块状态按当前路径即时检查：缺失项在运行时会自动回退，不会导致启动失败。";
		col.at<Id("modelLoadNote")>().textColor = mk::Col::TextDisabled;

		auto& deviceCard = tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelScroll"),
			Id("tabModelCol"), Id("deviceCard")>();
		style_card(deviceCard, fs);
		auto& deviceCol = deviceCard.child;
		deviceCol.spacing = fs * 0.4f;
		auto& deviceHead = deviceCol.at<Id("deviceHead")>();
		deviceHead.title = "推理设备";
		deviceHead.subtitle = "每个模型/模型组单独选择 CPU 或 GPU；默认 GPU，龙猫默认 CPU";
		auto& deviceIntro = deviceCol.at<Id("deviceIntro")>();
		deviceIntro.text = "GPU 选项需要对应运行时模块（voc_gpu.dll / gsv_gpu.dll / rvc_gpu.dll / rvc_train_gpu.dll / rvc_realtime_gpu.dll）；"
			"模块缺失时自动回退 CPU。龙猫文本/VAE 暂未拆 GPU 模块，保持 CPU。修改后点下方「保存设置」。";
		deviceIntro.textColor = mk::Col::TextDisabled;
		auto& deviceMatrix = deviceCol.at<Id("deviceMatrix")>();
		deviceMatrix.idname = "##settingsDeviceMatrix";
		deviceMatrix.border = false;
		deviceMatrix.padding = Vec2{fs * 0.4f, fs * 0.25f};
		deviceMatrix.flags = mk::WinNoScrollbar | mk::WinNoScrollWithMouse;
		deviceMatrix.body = [this](const Vec2&) { draw_device_matrix(metrics::screenContentRect()); };

		const auto bind_folder = [&a](auto& row, const char* label, std::string AppConfig::*field,
			std::function<std::string()> auto_fn, const char* toast_text, bool reload_engine) {
			row.label = label;
			row.compact = true;
			row.valueFn = [&a, field, auto_fn] { return model_path_text(a.cfg.*field, auto_fn()); };
			row.onOpen = [&a, field] { a.open_path(a.cfg.*field); };
			row.onBrowse = [&a, field, toast_text, reload_engine, label] {
				dialogs().pick_folder([&a, field, toast_text, reload_engine](const std::string& path) {
					if (path.empty()) return;
					a.cfg.*field = path;
					a.dirty_settings = true;
					if (reload_engine) a.invalidate_engine("模型路径已修改");
					a.toast(std::string(toast_text) + "；记得保存设置");
				}, label);
			};
		};
		bind_folder(col.at<Id("mlRowLongcat")>(), "模型目录（longcat_3.5b）", &AppConfig::models_dir,
			[] { return AppConfig::auto_models_dir(); }, "龙猫模型目录已更新", true);
		bind_folder(col.at<Id("mlRowGsvModels")>(), "模型目录（v5turbo / v5dev）", &AppConfig::gsv_models,
			[&a] { return AppConfig::auto_gsv_models(a.cfg.gsv_version); }, "GSV 模型目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvFrontend")>(), "文本前端目录（frontend）", &AppConfig::gsv_frontend,
			[] { return AppConfig::auto_gsv_frontend(); }, "GSV 文本前端目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvUvr")>(), "分离模型目录（uvr）", &AppConfig::gsv_uvr,
			[] { return AppConfig::auto_gsv_uvr(); }, "GSV 分离模型目录已更新", false);
		bind_folder(col.at<Id("mlRowGsvTrainingBase")>(), "微调底模目录（training_base）", &AppConfig::gsv_training_base,
			[] { return AppConfig::auto_gsv_training_base(); }, "GSV 微调底模目录已更新", false);
		bind_folder(col.at<Id("mlRowRvcRoot")>(), "RVC 包根目录（assets）", &AppConfig::rvc_root,
			[] { return AppConfig::auto_rvc_root(); }, "RVC 包根目录已更新", false);

		const auto bind_file = [&a](auto& row, const char* label, std::string AppConfig::*field,
			std::function<std::string()> auto_fn, const char* filter, const char* toast_text) {
			row.label = label;
			row.compact = true;
			row.valueFn = [&a, field, auto_fn] { return model_path_text(a.cfg.*field, auto_fn()); };
			row.onOpen = [&a, field] { a.open_path(a.cfg.*field); };
			row.onBrowse = [&a, field, filter, toast_text, label] {
				dialogs().pick_file([&a, field, toast_text](const std::string& path) {
					if (path.empty()) return;
					a.cfg.*field = path;
					a.dirty_settings = true;
					a.toast(std::string(toast_text) + "；记得保存设置");
				}, label, {{"模型文件", filter}, {"所有文件", "*.*"}});
			};
		};
		bind_file(col.at<Id("mlRowRvcModel")>(), "默认推理权重（.pth）", &AppConfig::rvc_model,
			[] { return AppConfig::auto_rvc_model(); }, "*.pth", "RVC 推理权重已更新");
		bind_file(col.at<Id("mlRowRvcIndex")>(), "检索索引（.index，可选）", &AppConfig::rvc_index,
			[] { return AppConfig::auto_rvc_index(); }, "*.index", "RVC 索引已更新");

		col.at<Id("mlLongcatHead"), Id("mlLongcatDefault")>().label = "恢复自动";
		col.at<Id("mlLongcatHead"), Id("mlLongcatDefault")>().onClick = [&a] {
			a.cfg.models_dir = AppConfig::auto_models_dir();
			a.dirty_settings = true;
			a.invalidate_engine("模型目录已恢复自动");
			a.toast("龙猫模型目录已恢复为自动探测");
		};
		col.at<Id("mlGsvHead"), Id("mlGsvDefault")>().label = "恢复自动";
		col.at<Id("mlGsvHead"), Id("mlGsvDefault")>().onClick = [&a] {
			a.cfg.gsv_models = AppConfig::auto_gsv_models(a.cfg.gsv_version);
			a.cfg.gsv_frontend = AppConfig::auto_gsv_frontend();
			a.cfg.gsv_uvr = AppConfig::auto_gsv_uvr();
			a.cfg.gsv_training_base = AppConfig::auto_gsv_training_base();
			a.dirty_settings = true;
			a.toast("GSV 模型路径已恢复为自动探测");
		};
		col.at<Id("mlRvcHead"), Id("mlRvcDefault")>().label = "恢复自动";
		col.at<Id("mlRvcHead"), Id("mlRvcDefault")>().onClick = [&a] {
			a.cfg.rvc_root = AppConfig::auto_rvc_root();
			a.cfg.rvc_model = AppConfig::auto_rvc_model();
			a.cfg.rvc_index = AppConfig::auto_rvc_index();
			a.dirty_settings = true;
			a.toast("RVC 模型路径已恢复为自动探测");
		};
	}

	// ---------------------------- 生成 ----------------------------
	{
		auto& card = tabs.at<Id("tabGenerate"), Id("tabGenerateWrap"), Id("genScroll"), Id("tabGenerateCol"), Id("genCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.4f;

		auto& head = col.at<Id("genHead")>();
		head.title = "生成";
		head.subtitle = "影响所有生成的默认参数";

		auto& intro = col.at<Id("genIntro")>();
		intro.text = "不认识这些参数没关系：选一个预设即可；想微调再动下面的项。";
		intro.textColor = mk::Col::TextDisabled;

		auto& presetRow = col.at<Id("genPresetRow")>();
		presetRow.at<Id("genPresetLabel")>().text = "质量预设";
		presetRow.at<Id("genPresetLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(presetRow.at<Id("genPresetGrow")>(), 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_gen_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("生成预设：") + AppConfig::gen_preset_label(a.cfg.gen_preset));
		};
		presetRow.at<Id("genQuick")>().label = "快速";
		presetRow.at<Id("genQuick")>().onClick = [apply] { apply("quick"); };
		presetRow.at<Id("genStd")>().label = "标准";
		presetRow.at<Id("genStd")>().onClick = [apply] { apply("standard"); };
		presetRow.at<Id("genHigh")>().label = "高质量";
		presetRow.at<Id("genHigh")>().onClick = [apply] { apply("high"); };

		col.at<Id("genPresetHint")>().textColor = mk::Col::TextDisabled;
		col.at<Id("genPresetHint")>().text = "快速 = 24 步更省时间；标准 = 32 步（推荐）；高质量 = 40 步更细腻。";

		auto& stepsHead = col.at<Id("stepsHead")>();
		stepsHead.at<Id("stepsLabel")>().text = "采样步数";
		stepsHead.at<Id("stepsLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(stepsHead.at<Id("stepsGrow")>(), 1.0f);
		auto& steps = col.at<Id("steps")>();
		steps.name = "";
		steps.hideValue = true;
		steps.value = &a.cfg.steps;
		steps.mn = 16;
		steps.mx = 48;
		steps.format = "%d";
		steps.onChange = [&a](const std::int32_t&) {
			a.cfg.gen_preset = "custom";
			a.dirty_settings = true;
		};
		col.at<Id("stepsHint")>().text = "步数越多越细腻，但更慢（推荐 32）。";
		col.at<Id("stepsHint")>().textColor = mk::Col::TextDisabled;

		auto& guideHead = col.at<Id("guideHead")>();
		guideHead.at<Id("guideLabel")>().text = "引导强度";
		guideHead.at<Id("guideLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(guideHead.at<Id("guideGrow")>(), 1.0f);
		auto& guidance = col.at<Id("guidance")>();
		guidance.name = "";
		guidance.hideValue = true;
		guidance.value = &a.cfg.guidance;
		guidance.mn = 3.0f;
		guidance.mx = 6.0f;
		guidance.format = "%.1f";
		guidance.onChange = [&a](float) {
			a.cfg.gen_preset = "custom";
			a.dirty_settings = true;
		};
		col.at<Id("guidanceHint")>().text = "越大越贴近参考音色，过大可能出现杂音（推荐 4.0）。";
		col.at<Id("guidanceHint")>().textColor = mk::Col::TextDisabled;

		col.at<Id("methodLabel")>().text = "引导方式";
		col.at<Id("methodLabel")>().textColor = mk::Col::TextDisabled;
		auto& methodRow = col.at<Id("methodRow")>();
		setStretch(methodRow.at<Id("methodGrow")>(), 1.0f);
		auto& apg = methodRow.at<Id("methodApg")>();
		apg.label = "APG 推荐";
		apg.onClick = [&a] {
			a.cfg.method = 0;
			a.invalidate_engine("引导方式已切换");
			a.toast("引导方式：APG（推荐）");
		};
		auto& cfgBtn = methodRow.at<Id("methodCfg")>();
		cfgBtn.label = "CFG 经典";
		cfgBtn.onClick = [&a] {
			a.cfg.method = 1;
			a.invalidate_engine("引导方式已切换");
			a.toast("引导方式：CFG（经典）");
		};
		col.at<Id("methodHint")>().text = "APG 更稳定，CFG 是传统做法（一般不需要改）。";
		col.at<Id("methodHint")>().textColor = mk::Col::TextDisabled;

		col.at<Id("encoderLabel")>().text = "参考音编码器";
		col.at<Id("encoderLabel")>().textColor = mk::Col::TextDisabled;
		auto& encoder = col.at<Id("encoder")>();
		encoder.name = "";
		encoder.current = &encoder_index;
		encoder.items = kEncoderItems;
		encoder.count = 2;
		col.at<Id("encoderHint")>().text = "vae_encoder.pt 更明亮，vae_encoder_mean.pt 更闷（默认前者）。";
		col.at<Id("encoderHint")>().textColor = mk::Col::TextDisabled;

		setStretch(col.at<Id("genFill")>(), 1.0f);
	}

	// ---------------------------- 声音切片 ----------------------------
	{
		auto& card = tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll"), Id("tabSliceCol"), Id("sliceCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.4f;

		auto& head = col.at<Id("sliceHead")>();
		head.title = "声音切片";
		head.subtitle = "把长录音切成一句一句的音色包";

		col.at<Id("sliceIntro")>().text =
			"给「音色工厂」用：从整段录音里找出每句台词，切成单独的音色包。不想细调就选预设。";
		col.at<Id("sliceIntro")>().textColor = mk::Col::TextDisabled;

		auto& presetRow = col.at<Id("slicePresetRow")>();
		presetRow.at<Id("slicePresetLabel")>().text = "切片预设";
		presetRow.at<Id("slicePresetLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(presetRow.at<Id("slicePresetGrow")>(), 1.0f);
		auto apply = [&a](const char* preset) {
			AppConfig::apply_slice_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("切片预设：") + AppConfig::slice_preset_label(a.cfg.slice_preset));
		};
		presetRow.at<Id("sliceQuick")>().label = "快速";
		presetRow.at<Id("sliceQuick")>().onClick = [apply] { apply("quick"); };
		presetRow.at<Id("sliceStd")>().label = "标准";
		presetRow.at<Id("sliceStd")>().onClick = [apply] { apply("standard"); };
		presetRow.at<Id("sliceHigh")>().label = "高质量";
		presetRow.at<Id("sliceHigh")>().onClick = [apply] { apply("high"); };
		col.at<Id("slicePresetHint")>().text =
			"快速 = 不找回漏句；标准 = 推荐；高质量 = 门槛更严、只保留高置信片段。";
		col.at<Id("slicePresetHint")>().textColor = mk::Col::TextDisabled;

		col.at<Id("sliceModelLabel")>().text = "识别与对齐模型";
		col.at<Id("sliceModelLabel")>().textColor = mk::Col::TextDisabled;

		auto& whisper = col.at<Id("sliceWhisper")>();
		whisper.label = "语音识别模型（ggml-*.bin）";
		whisper.compact = true;
		whisper.valueFn = [&a] {
			return a.cfg.whisper_model.empty() ? std::string("（未设置：用启发式切分）") : a.cfg.whisper_model;
		};
		whisper.onOpen = [&a] { a.open_path(a.cfg.whisper_model); };
		whisper.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.whisper_model = path;
				a.toast("语音识别模型已更新");
			}, "选择 whisper 模型", {{"whisper 模型", "*.bin"}, {"所有文件", "*.*"}});
		};

		auto& vad = col.at<Id("sliceVad")>();
		vad.label = "人声检测模型（silero_vad.jit）";
		vad.compact = true;
		vad.valueFn = [&a] {
			return a.cfg.vad_model.empty() ? std::string("（未设置：用能量法）") : a.cfg.vad_model;
		};
		vad.onOpen = [&a] { a.open_path(a.cfg.vad_model); };
		vad.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.vad_model = path;
				a.toast("人声检测模型已更新");
			}, "选择 Silero VAD 模型", {{"Silero VAD 模型", "*.jit"}, {"所有文件", "*.*"}});
		};

		auto& ctc = col.at<Id("sliceCtc")>();
		ctc.label = "边界精修模型（wav2vec2 *.pt）";
		ctc.compact = true;
		ctc.valueFn = [&a] {
			return a.cfg.ctc_model.empty() ? std::string("（未设置：不精修切点）") : a.cfg.ctc_model;
		};
		ctc.onOpen = [&a] { a.open_path(a.cfg.ctc_model); };
		ctc.onBrowse = [&a] {
			dialogs().pick_file([&a](const std::string& path) {
				if (path.empty()) return;
				a.cfg.ctc_model = path;
				a.cfg.ctc_vocab = path_join(path_parent(path), "vocab.json");
				a.toast(path_exists(a.cfg.ctc_vocab) ? "边界精修模型已更新" : "已选模型，但同目录没有 vocab.json");
			}, "选择 CTC 对齐模型", {{"TorchScript 模型", "*.pt"}, {"所有文件", "*.*"}});
		};

		col.at<Id("sliceModelHint")>().text =
			"留空也能用，但准确率会下降；三个都建议配上（下载见 docs 目录）。";
		col.at<Id("sliceModelHint")>().textColor = mk::Col::TextDisabled;

		auto& confHead = col.at<Id("confHead")>();
		confHead.at<Id("confLabel")>().text = "切片可信度门槛";
		confHead.at<Id("confLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(confHead.at<Id("confGrow")>(), 1.0f);
		auto& conf = col.at<Id("sliceConf")>();
		conf.name = "";
		conf.hideValue = true;
		conf.value = &min_conf;
		conf.mn = 0.0f;
		conf.mx = 100.0f;
		conf.format = "%.0f%%";
		conf.onChange = [this, &a](float v) {
			min_conf = v;
			a.cfg.min_confidence = static_cast<double>(v) / 100.0;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
		};
		col.at<Id("confHint")>().text =
			"低于门槛的片段进「待复核」、不会直接入库；调低会多收但可能夹带杂音（推荐 30%）。";
		col.at<Id("confHint")>().textColor = mk::Col::TextDisabled;

		auto& toggles = col.at<Id("sliceToggles")>();
		toggles.spacing = fs * 0.9f;
		setStretch(toggles.at<Id("sliceToggleGrow")>(), 1.0f);
		auto& segAsr = toggles.at<Id("segAsr")>();
		segAsr.name = "逐段识别台词";
		segAsr.checked = &a.cfg.segment_asr;
		segAsr.onChange = [&a](bool v) {
			a.cfg.segment_asr = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "文本证据：逐段识别（更准、稍慢）" : "文本证据：整段切片（更快、较差）");
		};
		auto& recover = toggles.at<Id("recover")>();
		recover.name = "自动找回漏句";
		recover.checked = &a.cfg.recover_missed;
		recover.onChange = [&a](bool v) {
			a.cfg.recover_missed = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "已开启：把漏掉的台词找回来" : "已关闭：不找回漏句");
		};
		auto& strict = toggles.at<Id("strict")>();
		strict.name = "只保留高置信片段";
		strict.checked = &a.cfg.strict_quality;
		strict.onChange = [&a](bool v) {
			a.cfg.strict_quality = v;
			a.cfg.slice_preset = "custom";
			a.dirty_settings = true;
			a.toast(v ? "开启：只收高置信片段（数量会减少）" : "关闭：待复核片段也保留");
		};
		col.at<Id("toggleHint")>().text =
			"逐段识别更准但更慢；找回漏句能补回漏掉的台词；严格模式只收最可靠的片段。";
		col.at<Id("toggleHint")>().textColor = mk::Col::TextDisabled;

		auto& adv = col.at<Id("sliceAdvanced")>();
		adv.title = "高级参数（一般不用改）";
		auto& advCol = adv.at<Id("sliceAdvancedCol")>();
		advCol.spacing = fs * 0.4f;

		// 语音段预设：只改下面「留白 / 合并 / 最短」三个数（顶部切片预设管的是另一组参数）
		auto& vadPresetRow = advCol.at<Id("vadPresetRow")>();
		vadPresetRow.at<Id("vadPresetLabel")>().text = "语音段预设";
		vadPresetRow.at<Id("vadPresetLabel")>().textColor = mk::Col::TextDisabled;
		setStretch(vadPresetRow.at<Id("vadPresetGrow")>(), 1.0f);
		auto apply_vad = [&a](const char* preset) {
			AppConfig::apply_vad_preset(a.cfg, preset);
			a.dirty_settings = true;
			a.toast(std::string("语音段预设：") + AppConfig::vad_preset_label(a.cfg.vad_preset));
		};
		vadPresetRow.at<Id("vadPresetLoose")>().label = "松散";
		vadPresetRow.at<Id("vadPresetLoose")>().onClick = [apply_vad] { apply_vad("loose"); };
		vadPresetRow.at<Id("vadPresetStd")>().label = "标准";
		vadPresetRow.at<Id("vadPresetStd")>().onClick = [apply_vad] { apply_vad("standard"); };
		vadPresetRow.at<Id("vadPresetStrict")>().label = "严格";
		vadPresetRow.at<Id("vadPresetStrict")>().onClick = [apply_vad] { apply_vad("strict"); };
		advCol.at<Id("vadPresetHint")>().textColor = mk::Col::TextDisabled;

		advCol.at<Id("vadLabel")>().text = "语音段参数（秒）";
		advCol.at<Id("vadLabel")>().textColor = mk::Col::TextDisabled;
		auto& vadRow = advCol.at<Id("vadRow")>();
		vadRow.spacing = fs * 0.4f;
		auto& pad = vadRow.at<Id("vadPad")>();
		pad.value = &vad_pad;
		pad.speed = 0.005f;
		pad.mn = 0.0f;
		pad.mx = 0.20f;
		pad.format = "留白 %.2f";
		pad.onChange = [this, &a](float v) {
			vad_pad = v;
			a.cfg.vad_padding = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		auto& gap = vadRow.at<Id("vadGap")>();
		gap.value = &vad_gap;
		gap.speed = 0.005f;
		gap.mn = 0.0f;
		gap.mx = 1.0f;
		gap.format = "合并 %.2f";
		gap.onChange = [this, &a](float v) {
			vad_gap = v;
			a.cfg.vad_min_gap = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		auto& minSpeech = vadRow.at<Id("vadMin")>();
		minSpeech.value = &vad_min;
		minSpeech.speed = 0.005f;
		minSpeech.mn = 0.05f;
		minSpeech.mx = 1.0f;
		minSpeech.format = "最短 %.2f";
		minSpeech.onChange = [this, &a](float v) {
			vad_min = v;
			a.cfg.vad_min_speech = v;
			a.cfg.vad_preset = "custom";
			a.dirty_settings = true;
		};
		advCol.at<Id("vadHint")>().text =
			"留白：每句两端多留一点气声；合并：短于此的停顿算同一句；最短：太短的片段丢弃。";
		advCol.at<Id("vadHint")>().textColor = mk::Col::TextDisabled;

		advCol.at<Id("engineLabel")>().text = "切片引擎";
		advCol.at<Id("engineLabel")>().textColor = mk::Col::TextDisabled;
		auto& engineRow = advCol.at<Id("engineRow")>();
		setStretch(engineRow.at<Id("engineGrow")>(), 1.0f);
		auto& engineStd = engineRow.at<Id("engineStd")>();
		engineStd.label = "标准（推荐）";
		engineStd.onClick = [&a] {
			a.cfg.aligner = "v5";
			a.dirty_settings = true;
			a.toast("切片引擎：标准");
		};
		auto& engineCompat = engineRow.at<Id("engineCompat")>();
		engineCompat.label = "兼容旧版";
		engineCompat.onClick = [&a] {
			a.cfg.aligner = "v4";
			a.dirty_settings = true;
			a.toast("切片引擎：兼容旧版");
		};
		advCol.at<Id("engineHint")>().text = "标准引擎切得更准；兼容旧版仅在排查问题时使用。";
		advCol.at<Id("engineHint")>().textColor = mk::Col::TextDisabled;

		setStretch(col.at<Id("sliceFill")>(), 1.0f);
	}

	// ---------------------------- 外观 ----------------------------
	{
		auto& card = tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll"), Id("tabLookCol"), Id("lookCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.5f;

		auto& head = col.at<Id("lookHead")>();
		head.title = "外观";
		head.subtitle = "主题与界面缩放";

		col.at<Id("themeLabel")>().text = "界面主题";
		col.at<Id("themeLabel")>().textColor = mk::Col::TextDisabled;

		auto& themeRow = col.at<Id("themeRow")>();
		setStretch(themeRow.at<Id("themeGrow")>(), 1.0f);
		auto& dark = themeRow.at<Id("themeDark")>();
		dark.label = "暗夜 深色";
		dark.onClick = [&a] {
			a.cfg.light_theme = false;
			if (hooks().apply_theme) hooks().apply_theme(false);
			a.toast("已切换到暗夜主题");
		};
		auto& light = themeRow.at<Id("themeLight")>();
		light.label = "晨光 浅色";
		light.onClick = [&a] {
			a.cfg.light_theme = true;
			if (hooks().apply_theme) hooks().apply_theme(true);
			a.toast("已切换到晨光主题");
		};

		col.at<Id("scaleInfo")>().key = "界面缩放";
		auto& slider = col.at<Id("scale")>();
		slider.value = &scale_percent;
		slider.mn = 85.0f;
		slider.mx = 130.0f;
		slider.format = "%.0f%%";
		slider.hideValue = true;
		slider.onChange = [this, &a](float percent) {
			scale_percent = percent;
			a.cfg.font_scale = percent / 100.0f;
			if (hooks().apply_font_scale) hooks().apply_font_scale(a.cfg.font_scale);
		};
		col.at<Id("scaleHint")>().text = "调整后立即生效，所有界面一起放大/缩小。";
		col.at<Id("scaleHint")>().textColor = mk::Col::TextDisabled;
		setStretch(col.at<Id("lookFill")>(), 1.0f);
	}

	// ---------------------------- 关于 ----------------------------
	{
		auto& card = tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll"), Id("tabAboutCol"), Id("aboutCard")>();
		auto& col = card.child;
		col.spacing = fs * 0.5f;

		auto& head = col.at<Id("aboutHead")>();
		head.title = "关于";
		head.subtitle = "声匠 · 音色克隆工作台";

		col.at<Id("abVer")>().key = "版本";
		col.at<Id("abVer")>().value = "v1.0.0";
		col.at<Id("abUi")>().key = "界面框架";
		col.at<Id("abUi")>().value = "mkui / ImGui · C++23";
		col.at<Id("abEngine")>().key = "推理引擎";
		col.at<Id("abEngine")>().value = "LibTorch · AVX512 CPU";
		col.at<Id("abModel")>().key = "模型";
		col.at<Id("abModel")>().value = "LongCat-AudioDiT-3.5B";
		col.at<Id("abSpec")>().key = "输出规格";
		col.at<Id("abSpec")>().value = "24 kHz · 16 bit · 单声道";
		col.at<Id("abCfg")>().key = "设置文件";
		col.at<Id("abCfg")>().value = a.cfg.settings_path();
		setStretch(col.at<Id("aboutFill")>(), 1.0f);

		setStretch(col.at<Id("aboutBtns1"), Id("aboutGrow1")>(), 1.0f);
		setStretch(col.at<Id("aboutBtns2"), Id("aboutGrow2")>(), 1.0f);

		auto& docs = col.at<Id("aboutBtns1"), Id("docs")>();
		docs.label = "打开文档";
		docs.onClick = [&a] { a.open_path(path_join(a.cfg.root, "docs")); };
		auto& rootDir = col.at<Id("aboutBtns1"), Id("rootDir")>();
		rootDir.label = "工作区目录";
		rootDir.onClick = [&a] { a.open_path(a.cfg.root); };

		auto& reset = col.at<Id("aboutBtns2"), Id("reset")>();
		reset.label = "恢复默认设置";
		reset.onClick = [&a] {
			const AppConfig d = AppConfig::defaults();
			a.cfg.root = d.root;
			a.cfg.models_dir = d.models_dir;
			a.cfg.voices_dir = d.voices_dir;
			a.cfg.output_dir = d.output_dir;
			a.cfg.gsv_models = d.gsv_models;
			a.cfg.gsv_frontend = d.gsv_frontend;
			a.cfg.gsv_uvr = d.gsv_uvr;
			a.cfg.gsv_training_base = d.gsv_training_base;
			a.cfg.rvc_root = d.rvc_root;
			a.cfg.rvc_model = d.rvc_model;
			a.cfg.rvc_index = d.rvc_index;
			a.cfg.whisper_model = d.whisper_model;
			a.cfg.vad_model = d.vad_model;
			a.cfg.ctc_model = d.ctc_model;
			a.cfg.ctc_vocab = d.ctc_vocab;
			a.cfg.steps = d.steps;
			a.cfg.guidance = d.guidance;
			a.cfg.method = d.method;
			AppConfig::apply_slice_preset(a.cfg, "standard");
			AppConfig::apply_gen_preset(a.cfg, "standard");
			a.rescan_library();
			a.rescan_results();
			a.toast("已恢复默认路径与参数");
		};
		auto& quit = col.at<Id("aboutBtns2"), Id("quit")>();
		quit.label = "退出应用";
		quit.onClick = [] {
			if (hooks().request_close) hooks().request_close();
		};
	}

	// 冒烟钩子：VOC_GUI_SETTINGS_TAB=general|model|generate|slice|hardware|look|about
	// 指定设置页初始页签（无头截图验证用；正常使用不设置）
	if (const char* tab = std::getenv("VOC_GUI_SETTINGS_TAB"); tab != nullptr && *tab != '\0') {
		const std::string_view name = tab;
		int index = 0;
		if (name == "model") index = 1;
		else if (name == "generate") index = 0;   // 生成页已隐藏，参数在「声音克隆」页
		else if (name == "slice") index = 2;
		else if (name == "hardware") index = 3;
		else if (name == "look") index = 4;
		else if (name == "about") index = 5;
		root.at<Id("setTabs")>().select(index);
	}
}

// ============================ 绘制（逐帧同步 + 布局） ============================

void SettingsPage::draw(const Rect& r) {
	if (!app) return;
	App& a = *app;
	const float fs = metrics::fontSize();
	const Palette& p = pal();

	root.spacing = fs * 0.55f;

	auto& tabs = root.at<Id("setTabs")>();
	// 页签条几何随字号缩放
	tabs.padding = ImVec2{fs * 0.90f, fs * 0.36f};
	tabs.spacing = fs * 0.55f;

	// 页签内容包 ScrollArea：高度 = 页面高 - 页签条 - 间距（内容超出时页内滚动，不再被裁）
	{
		const float barH = fs + fs * 0.36f * 2.0f;   // 与 tabs.padding.y 一致
		const float gap = fs * 0.55f;
		const float scrollH = std::max(140.0f, r.h - barH - gap - 2.0f);
		const auto setup_scroll = [&](auto& s) {
			s.height = scrollH;
			s.border = false;
			s.padding = ImVec2{fs * 0.15f, fs * 0.15f};
			s.spacing = fs * 0.55f;
		};
		setup_scroll(tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll")>());
		setup_scroll(tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelScroll")>());
		setup_scroll(tabs.at<Id("tabGenerate"), Id("tabGenerateWrap"), Id("genScroll")>());
		setup_scroll(tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll")>());
		setup_scroll(tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll")>());
		setup_scroll(tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll")>());
	}

	// —— 六张卡片：统一样式与间距 ——
	auto& pathsCard = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("pathsCard")>();
	auto& modelsCard = tabs.at<Id("tabGeneral"), Id("tabGeneralWrap"), Id("generalScroll"), Id("tabGeneralCol"), Id("modelsCard")>();
	auto& modelLoadCard = tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelScroll"), Id("tabModelCol"), Id("modelLoadCard")>();
	auto& genCard = tabs.at<Id("tabGenerate"), Id("tabGenerateWrap"), Id("genScroll"), Id("tabGenerateCol"), Id("genCard")>();
	auto& sliceCard = tabs.at<Id("tabSlice"), Id("tabSliceWrap"), Id("sliceScroll"), Id("tabSliceCol"), Id("sliceCard")>();
	auto& lookCard = tabs.at<Id("tabLook"), Id("tabLookWrap"), Id("lookScroll"), Id("tabLookCol"), Id("lookCard")>();
	auto& aboutCard = tabs.at<Id("tabAbout"), Id("tabAboutWrap"), Id("aboutScroll"), Id("tabAboutCol"), Id("aboutCard")>();
	style_card(pathsCard, fs);
	style_card(modelsCard, fs);
	style_card(modelLoadCard, fs);
	style_card(genCard, fs);
	style_card(sliceCard, fs);
	style_card(lookCard, fs);
	style_card(aboutCard, fs);

	pathsCard.child.spacing = fs * 0.5f;
	modelsCard.child.spacing = fs * 0.3f;
	modelLoadCard.child.spacing = fs * 0.4f;
	genCard.child.spacing = fs * 0.4f;
	sliceCard.child.spacing = fs * 0.4f;
	lookCard.child.spacing = fs * 0.5f;
	aboutCard.child.spacing = fs * 0.5f;

	auto& modelsCol = modelsCard.child;
	modelsCol.at<Id("modelsFiles")>().spacing = fs * 0.16f;
	modelsCol.at<Id("modelsActions")>().spacing = fs * 0.4f;

	// —— 模型扫描缓存（不每帧 stat）——
	if (!model_valid || model_dir != a.cfg.models_dir || model_encoder != a.cfg.encoder
		|| model_engine != a.engine.state || ++model_tick >= 30) {
		model = a.model_status();
		model_valid = true;
		model_tick = 0;
		model_dir = a.cfg.models_dir;
		model_encoder = a.cfg.encoder;
		model_engine = a.engine.state;
	}

	// 模型卡：副标题 + 文件行 + 问题行
	{
		auto& head = modelsCol.at<Id("modelsHead")>();
		head.subtitle = package_text(model);
		head.subtitle_tint = model.package.empty() ? p.text_dim
			: (model.package_ok ? Vec4(-1.0f, 0.0f, 0.0f, 0.0f) : p.danger);
	}
	{
		const auto fill_file = [&](auto& row, std::size_t index) {
			if (index < model.files.size()) {
				const ModelFileInfo& info = model.files[index];
				row.name = info.name;
				row.status = file_status_text(info);
				row.statusColor = file_status_color(info, p);
			} else {
				row.name = "-";
				row.status = "";
				row.statusColor = p.text_dim;
			}
		};
		auto& files = modelsCol.at<Id("modelsFiles")>();
		fill_file(files.at<Id("file0")>(), 0);
		fill_file(files.at<Id("file1")>(), 1);
		fill_file(files.at<Id("file2")>(), 2);
		fill_file(files.at<Id("file3")>(), 3);
		fill_file(files.at<Id("file4")>(), 4);

		auto& issues = modelsCol.at<Id("modelsActions"), Id("modelsIssues")>();
		const bool loading = a.engine.loading();
		if (loading) {
			issues.text = "加载中…";
			set_text_color(issues, p.accent);
		} else if (model.issues.empty()) {
			issues.text = model.package_ok ? "模型文件齐全" : "模型包尺寸不符";
			set_text_color(issues, model.package_ok ? p.text_dim : p.danger);
		} else {
			issues.text = issues_text(model);
			set_text_color(issues, p.danger);
		}
	}

	// —— 模型加载卡：按当前路径检查各模块区块（路径变化或每 30 帧刷新）——
	{
		auto& loadCol = modelLoadCard.child;
		const std::string key = a.cfg.models_dir + "|" + a.cfg.gsv_models + "|" + a.cfg.gsv_frontend + "|" +
			a.cfg.gsv_uvr + "|" + a.cfg.gsv_training_base + "|" + a.cfg.rvc_root + "|" + a.cfg.rvc_model + "|" +
			a.cfg.rvc_index;
		if (!ml_valid || key != ml_key || ++ml_tick >= 30) {
			ml_longcat_blocks = longcat_blocks(a.cfg);
			ml_gsv_blocks = gsv_blocks(a.cfg);
			ml_rvc_blocks = rvc_blocks(a.cfg);
			ml_valid = true;
			ml_key = key;
			ml_tick = 0;
		}
		const auto fill = [&](auto& row, const std::vector<ModelFileInfo>& blocks, std::size_t index) {
			if (index < blocks.size()) {
				row.name = blocks[index].name;
				row.status = file_status_text(blocks[index]);
				row.statusColor = file_status_color(blocks[index], p);
			} else {
				row.name = "-";
				row.status = "";
				row.statusColor = p.text_dim;
			}
		};
		fill(loadCol.at<Id("mlLongcatBlocks"), Id("mlLc0")>(), ml_longcat_blocks, 0);
		fill(loadCol.at<Id("mlLongcatBlocks"), Id("mlLc1")>(), ml_longcat_blocks, 1);
		fill(loadCol.at<Id("mlLongcatBlocks"), Id("mlLc2")>(), ml_longcat_blocks, 2);
		fill(loadCol.at<Id("mlLongcatBlocks"), Id("mlLc3")>(), ml_longcat_blocks, 3);
		fill(loadCol.at<Id("mlLongcatBlocks"), Id("mlLc4")>(), ml_longcat_blocks, 4);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv0")>(), ml_gsv_blocks, 0);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv1")>(), ml_gsv_blocks, 1);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv2")>(), ml_gsv_blocks, 2);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv3")>(), ml_gsv_blocks, 3);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv4")>(), ml_gsv_blocks, 4);
		fill(loadCol.at<Id("mlGsvBlocks"), Id("mlGsv5")>(), ml_gsv_blocks, 5);
		fill(loadCol.at<Id("mlRvcBlocks"), Id("mlRvc0")>(), ml_rvc_blocks, 0);
		fill(loadCol.at<Id("mlRvcBlocks"), Id("mlRvc1")>(), ml_rvc_blocks, 1);
		fill(loadCol.at<Id("mlRvcBlocks"), Id("mlRvc2")>(), ml_rvc_blocks, 2);
		fill(loadCol.at<Id("mlRvcBlocks"), Id("mlRvc3")>(), ml_rvc_blocks, 3);
	}

	// —— 生成页：预设高亮 + 数值文案 ——
	{
		auto& genCol = genCard.child;
		auto& presetRow = genCol.at<Id("genPresetRow")>();
		const auto style_preset = [&](auto& btn, bool active) {
			apply_button_style(btn, style_toggle(p, fs, active), fs);
		};
		style_preset(presetRow.at<Id("genQuick")>(), a.cfg.gen_preset == "quick");
		style_preset(presetRow.at<Id("genStd")>(), a.cfg.gen_preset == "standard");
		style_preset(presetRow.at<Id("genHigh")>(), a.cfg.gen_preset == "high");
		genCol.at<Id("genPresetHint")>().text = std::string("当前：")
			+ (a.cfg.gen_preset == "custom" ? "自定义" : AppConfig::gen_preset_label(a.cfg.gen_preset));

		auto& stepsHead = genCol.at<Id("stepsHead")>();
		stepsHead.at<Id("stepsValue")>().text = std::to_string(a.cfg.steps);
		styleOf(stepsHead.at<Id("stepsValue")>()).text = p.accent;

		auto& guideHead = genCol.at<Id("guideHead")>();
		{
			char buf[32];
			std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(a.cfg.guidance));
			guideHead.at<Id("guideValue")>().text = buf;
			styleOf(guideHead.at<Id("guideValue")>()).text = p.accent;
		}

		auto& methodRow = genCol.at<Id("methodRow")>();
		apply_button_style(methodRow.at<Id("methodApg")>(), style_toggle(p, fs, a.cfg.method == 0), fs);
		apply_button_style(methodRow.at<Id("methodCfg")>(), style_toggle(p, fs, a.cfg.method == 1), fs);

		if (encoder_index != a.cfg.encoder) {
			a.cfg.encoder = encoder_index;
			a.invalidate_engine("参考音编码器已切换");
		}
		encoder_index = a.cfg.encoder;
	}

	// —— 切片页：预设高亮 + 数值 + 高级区引擎高亮 ——
	{
		auto& sliceCol = sliceCard.child;
		auto& presetRow = sliceCol.at<Id("slicePresetRow")>();
		const auto style_preset = [&](auto& btn, bool active) {
			apply_button_style(btn, style_toggle(p, fs, active), fs);
		};
		style_preset(presetRow.at<Id("sliceQuick")>(), a.cfg.slice_preset == "quick");
		style_preset(presetRow.at<Id("sliceStd")>(), a.cfg.slice_preset == "standard");
		style_preset(presetRow.at<Id("sliceHigh")>(), a.cfg.slice_preset == "high");
		sliceCol.at<Id("slicePresetHint")>().text = std::string("当前：")
			+ (a.cfg.slice_preset == "custom" ? "自定义" : AppConfig::slice_preset_label(a.cfg.slice_preset));

		min_conf = static_cast<float>(a.cfg.min_confidence * 100.0);
		auto& confHead = sliceCol.at<Id("confHead")>();
		confHead.at<Id("confValue")>().text = std::to_string(static_cast<int>(min_conf + 0.5f)) + "%";
		styleOf(confHead.at<Id("confValue")>()).text = p.accent;

		vad_pad = static_cast<float>(a.cfg.vad_padding);
		vad_gap = static_cast<float>(a.cfg.vad_min_gap);
		vad_min = static_cast<float>(a.cfg.vad_min_speech);
		auto& advCol = sliceCol.at<Id("sliceAdvanced")>().at<Id("sliceAdvancedCol")>();
		auto& vadPresetRow = advCol.at<Id("vadPresetRow")>();
		style_preset(vadPresetRow.at<Id("vadPresetLoose")>(), a.cfg.vad_preset == "loose");
		style_preset(vadPresetRow.at<Id("vadPresetStd")>(), a.cfg.vad_preset == "standard");
		style_preset(vadPresetRow.at<Id("vadPresetStrict")>(), a.cfg.vad_preset == "strict");
		advCol.at<Id("vadPresetHint")>().text = std::string("当前：")
			+ (a.cfg.vad_preset == "custom" ? "自定义" : AppConfig::vad_preset_label(a.cfg.vad_preset))
			+ " · 松散 = 多收短句；标准 = 推荐；严格 = 只留长而干净的句子";
		auto& engineRow = advCol.at<Id("engineRow")>();
		apply_button_style(engineRow.at<Id("engineStd")>(), style_toggle(p, fs, a.cfg.aligner != "v4"), fs);
		apply_button_style(engineRow.at<Id("engineCompat")>(), style_toggle(p, fs, a.cfg.aligner == "v4"), fs);
	}

	// —— 外观：主题高亮 + 缩放同步 ——
	{
		auto& lookCol = lookCard.child;
		auto& themeRow = lookCol.at<Id("themeRow")>();
		apply_button_style(themeRow.at<Id("themeDark")>(), style_toggle(p, fs, !a.cfg.light_theme), fs);
		apply_button_style(themeRow.at<Id("themeLight")>(), style_toggle(p, fs, a.cfg.light_theme), fs);

		scale_percent = a.cfg.font_scale * 100.0f;
		char buf[32];
		std::snprintf(buf, sizeof(buf), "%d%%", static_cast<int>(scale_percent + 0.5f));
		lookCol.at<Id("scaleInfo")>().value = buf;
	}

	// —— 关于：设置文件路径 ——
	aboutCard.child.at<Id("abCfg")>().value = a.cfg.settings_path();

	auto& deviceCard = tabs.at<Id("tabModel"), Id("tabModelWrap"), Id("modelScroll"), Id("tabModelCol"),
		Id("deviceCard")>();
	sizeOf(deviceCard.child.at<Id("deviceMatrix")>()).fixedHEm = 40.0f;
	layout(root, r);
}

} // namespace voc::ui
