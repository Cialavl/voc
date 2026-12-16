#include <windows.h>

#include <cmath>
#include <cstdlib>
import std;
import voc.workflows.settings.config;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {
namespace {

std::string escape(std::string_view s) {
	std::string out;
	out.reserve(s.size() + 8);
	for (const char c : s) {
		if (c == '\\') out += "\\\\";
		else if (c == '\n') out += "\\n";
		else if (c == '\r') continue;
		else out += c;
	}
	return out;
}

std::string unescape(std::string_view s) {
	std::string out;
	out.reserve(s.size());
	for (std::size_t i = 0; i < s.size(); ++i) {
		if (s[i] == '\\' && i + 1 < s.size()) {
			const char n = s[++i];
			if (n == 'n') out += '\n';
			else if (n == 't') out += '\t';
			else out += n;
		} else {
			out += s[i];
		}
	}
	return out;
}

// 语音段参数的三档预设（只动 vad_padding / vad_min_gap / vad_min_speech）
struct VadPresetProfile {
	const char* key;
	const char* label;
	double padding;     // 每句两端外扩（秒）
	double min_gap;     // 小于此的停顿并入同一句（秒）
	double min_speech;  // 短于此的语音岛丢弃（秒）
};

constexpr VadPresetProfile kVadPresets[] = {
	{"loose", "松散", 0.02, 0.08, 0.15},     // 多收短句，切得更碎
	{"standard", "标准", 0.02, 0.10, 0.25},  // 0.10s：避免短句间 0.15s 停顿被合并（实测会丢首句）
	{"strict", "严格", 0.04, 0.20, 0.40},    // 只留长而干净的句子
};

// 老配置文件没有 vad_preset：按当前三个数值反推，匹配不上就是 custom
std::string infer_vad_preset(const AppConfig& c) {
	for (const VadPresetProfile& p : kVadPresets) {
		if (std::fabs(c.vad_padding - p.padding) < 1e-6 && std::fabs(c.vad_min_gap - p.min_gap) < 1e-6
			&& std::fabs(c.vad_min_speech - p.min_speech) < 1e-6)
			return p.key;
	}
	return "custom";
}

} // namespace

void AppConfig::apply_gen_preset(AppConfig& c, const std::string& preset) {
	c.gen_preset = preset;
	if (preset == "quick") {
		c.steps = 24;
		c.guidance = 3.5f;
	} else if (preset == "high") {
		c.steps = 40;
		c.guidance = 5.0f;
	} else {
		c.gen_preset = "standard";
		c.steps = 32;
		c.guidance = 4.0f;
	}
	c.method = 0;   // APG（推荐）
}

void AppConfig::apply_slice_preset(AppConfig& c, const std::string& preset) {
	if (preset == "quick") {
		c.slice_preset = "quick";
		c.strict_quality = false;
		c.min_confidence = 0.30;
		c.segment_asr = true;
		c.recover_missed = false;
	} else if (preset == "high") {
		c.slice_preset = "high";
		c.strict_quality = true;
		c.min_confidence = 0.45;
		c.segment_asr = true;
		c.recover_missed = true;
	} else {
		c.slice_preset = "standard";
		c.strict_quality = false;
		c.min_confidence = 0.30;
		c.segment_asr = true;
		c.recover_missed = true;
	}
}

void AppConfig::apply_vad_preset(AppConfig& c, const std::string& preset) {
	for (const VadPresetProfile& p : kVadPresets) {
		if (preset == p.key) {
			c.vad_preset = p.key;
			c.vad_padding = p.padding;
			c.vad_min_gap = p.min_gap;
			c.vad_min_speech = p.min_speech;
			return;
		}
	}
	// 未知名字：退回标准档
	apply_vad_preset(c, "standard");
}

const char* AppConfig::vad_preset_label(const std::string& preset) {
	if (preset == "custom") return "自定义";
	for (const VadPresetProfile& p : kVadPresets) {
		if (preset == p.key) return p.label;
	}
	return "标准";
}

const char* AppConfig::gen_preset_label(const std::string& preset) {
	if (preset == "quick") return "快速";
	if (preset == "high") return "高质量";
	return "标准";
}

const char* AppConfig::slice_preset_label(const std::string& preset) {
	if (preset == "quick") return "快速";
	if (preset == "high") return "高质量";
	return "标准";
}

const char* AppConfig::method_name(int method) { return method == 1 ? "cfg" : "apg"; }
const char* AppConfig::encoder_file(int encoder) {
	return encoder == 1 ? "vae_encoder_mean.pt" : "vae_encoder.pt";
}
const char* AppConfig::method_label(int method) { return method == 1 ? "CFG 经典" : "APG 自适应"; }
const char* AppConfig::encoder_label(int encoder) {
	return encoder == 1 ? "vae_encoder_mean.pt" : "vae_encoder.pt";
}

std::string AppConfig::settings_path_for(const std::string& root) {
	return path_join(root, "config/settings.ini");
}

std::string AppConfig::settings_path() const { return settings_path_for(root); }

namespace {

// Resolve each resource separately so a partial workspace can use portable weights.
std::string resource(const std::string& relative, std::initializer_list<std::string> legacy = {},
                     bool file = false) {
	const auto standard = path_join(find_workspace_root(), relative);
	const auto present = [file](const std::string& path) {
		return file ? path_exists(path) && !is_directory(path) : is_directory(path);
	};
	if (present(standard)) return standard;
	const auto portable = path_join(exe_directory(), relative);
	if (present(portable)) return portable;
	for (const auto& path : legacy) if (present(path)) return path;
	return standard;
}

std::string gsv_resource(const std::string& name) {
	const auto root = find_workspace_root();
	return resource("models/gsv/" + name, {path_join(root, "gsv_cpp/out/models/" + name),
		path_join(root, "out/models/" + name), path_join(path_parent(root), "gsv_cpp/out/models/" + name)});
}

std::string first_file_with_ext(const std::string& dir, const char* extension, const char* prefer_substr) {
	std::string best;
	for (const DirEntry& entry : list_directory(dir)) {
		if (entry.directory) continue;
		if (path_extension(entry.name) != extension) continue;
		if (prefer_substr != nullptr && entry.name.find(prefer_substr) != std::string::npos) return entry.path;
		if (best.empty() || entry.name < path_filename(best)) best = entry.path;
	}
	return best;
}

} // namespace

std::string AppConfig::program_models_root() {
	const auto dir = resource("models");
	return is_directory(dir) ? dir : std::string{};
}

std::string AppConfig::auto_models_dir() {
	const auto root = find_workspace_root();
	const auto loose = resource("models/longcat");
	return resource("models/longcat/longcat_3.5b",
		{path_exists(path_join(loose, "text_encoder.pt")) ? loose : "",
		 path_join(root, "exported_models/longcat_3.5b")});
}

std::string AppConfig::auto_voices_dir() {
	return resource("voices", {path_join(find_workspace_root(), "audio_text/voices")});
}

std::string AppConfig::auto_gsv_root() {
	const auto root = find_workspace_root();
	if (is_directory(path_join(root, "models/gsv"))) return root;
	for (const auto& base : {root, path_parent(root)}) {
		const auto legacy = path_join(base, "gsv_cpp");
		if (is_directory(legacy)) return legacy;
	}
	return root;
}

std::string AppConfig::auto_gsv_models(int version) { return gsv_resource(version == 1 ? "v5dev" : "v5turbo"); }
std::string AppConfig::auto_gsv_frontend() { return gsv_resource("frontend"); }
std::string AppConfig::auto_gsv_uvr() { return gsv_resource("uvr"); }
std::string AppConfig::auto_gsv_train_graphs() { return gsv_resource("train"); }

std::string AppConfig::auto_gsv_training_base() {
	const std::string old = "GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v5-pretrained";
	return resource("models/gsv/training_base", {path_join(find_workspace_root(), old), path_join(path_parent(auto_gsv_root()), old)});
}

std::string AppConfig::auto_denoise_model(const std::string& gsv_root) {
	const std::string old = "GPT-SoVITS/tools/denoise-model/speech_frcrn_ans_cirm_16k/pytorch_model.bin";
	return resource("models/gsv/denoise/pytorch_model.bin", {
		path_join(path_parent(exe_directory()), "models/gsv/denoise/pytorch_model.bin"),
		path_join(gsv_root, "out/models/denoise/pytorch_model.bin"), path_join(find_workspace_root(), old),
		path_join(path_parent(gsv_root), old), path_join(path_parent(path_parent(gsv_root)), old),
		path_join(path_parent(find_workspace_root()), "voc/" + old)}, true);
}

std::string AppConfig::auto_rvc_root() { return resource("models/rvc"); }

std::vector<std::string> AppConfig::rvc_model_scan_dirs(const std::string& root) {
	if (root.empty()) return {};
	return {path_join(root, "models"), path_join(path_join(root, "assets"), "weights")};
}

std::string AppConfig::rvc_model_output_dir() const {
	const std::string root = rvc_root.empty() ? auto_rvc_root() : rvc_root;
	return rvc_model_scan_dirs(root).front();
}

namespace {
std::string rvc_model_at(const std::string& root) {
	if (root.empty()) return {};
	const auto dirs = AppConfig::rvc_model_scan_dirs(root);
	std::string found = first_file_with_ext(dirs[0], ".pth", nullptr);
	if (found.empty()) found = first_file_with_ext(dirs[1], ".pth", "infer");
	if (found.empty()) found = first_file_with_ext(dirs[1], ".pth", nullptr);
	return found;
}

std::string rvc_index_at(const std::string& root) {
	if (root.empty()) return {};
	std::string found = first_file_with_ext(path_join(root, "indices"), ".index", nullptr);
	if (found.empty())
		found = first_file_with_ext(path_join(path_join(root, "assets"), "indices"), ".index", nullptr);
	return found;
}

}

std::string AppConfig::auto_rvc_model() { return rvc_model_at(auto_rvc_root()); }
std::string AppConfig::auto_rvc_index() { return rvc_index_at(auto_rvc_root()); }

std::string AppConfig::auto_asr_dir(const std::string& relative) {
	return resource("models/asr/" + relative, {path_join(find_workspace_root(), "downloaded_models/" + relative)});
}

namespace {
std::string asr_file(const std::string& folder, const std::string& name, const char* extension = nullptr) {
	const auto root = find_workspace_root();
	const auto relative = "models/asr/" + folder;
	for (const auto& dir : {path_join(root, relative), path_join(exe_directory(), relative),
	                         path_join(root, "downloaded_models/" + folder)}) {
		const auto path = path_join(dir, name);
		if (path_exists(path) && !is_directory(path)) return path;
		if (extension) {
			const auto other = first_file_with_ext(dir, extension, folder == "whisper" ? "large-v3" : nullptr);
			if (!other.empty()) return other;
		}
	}
	return path_join(path_join(root, relative), name);
}
}

std::string AppConfig::auto_whisper_model() { return asr_file("whisper", "ggml-large-v3.bin", ".bin"); }
std::string AppConfig::auto_vad_model() { return asr_file("silero", "silero_vad.jit"); }
std::string AppConfig::auto_ctc_model() { return asr_file("wav2vec2", "wav2vec2_zh_traced.pt", ".pt"); }

std::string AppConfig::auto_ctc_vocab() {
	return path_join(path_parent(auto_ctc_model()), "vocab.json");
}

AppConfig AppConfig::defaults() {
	AppConfig c;
	c.root = find_workspace_root();
	c.models_dir = auto_models_dir();
	c.voices_dir = auto_voices_dir();
	c.output_dir = path_join(c.root, "output");
	c.raw_dir = resource("input", {path_join(c.root, "audio_text/raw")});
	c.whisper_model = auto_whisper_model();
	c.vad_model = auto_vad_model();
	c.ctc_model = auto_ctc_model();
	c.ctc_vocab = auto_ctc_vocab();
	const std::string rvc_train_root = path_join(c.root, "training/rvc");
	c.rvc_train_dataset = path_join(rvc_train_root, "dataset");
	c.gsv_root = auto_gsv_root();
	c.gsv_models = auto_gsv_models(0);
	c.gsv_frontend = auto_gsv_frontend();
	c.gsv_uvr = auto_gsv_uvr();
	c.gsv_training_base = auto_gsv_training_base();
	c.gsv_ref_wav = path_join(path_join(path_join(c.gsv_root, "input"), "ref"), "ref.wav");
	c.rvc_root = auto_rvc_root();
	c.rvc_model = auto_rvc_model();
	c.rvc_index = auto_rvc_index();
	// RVC 推理模型导出到默认加载位置（<rvc_root>/models），不再放进 training 目录。
	c.rvc_train_output = c.rvc_model_output_dir();
	c.gsv_text = "你好，世界。今天我们来测试一下 GPT-SoVITS 的语音合成效果。";
	return c;
}

// 注意：本函数会探测默认模型/音色/ASR 目录（目录枚举 + 文件存在性检查），属于可变耗时 I/O。
// GUI 由 WorkspaceSettings 在后台读取，CLI 可同步调用。
AppConfig AppConfig::load() {
	AppConfig c = defaults();
	const AppConfig fallback = c;   // 自动探测结果：设置里的坏路径回退到这里

	std::map<std::string, std::string> kv;
	const bool migrate = !path_exists(c.settings_path());
	const auto source = migrate ? path_join(c.root, "out/gui/settings.ini") : c.settings_path();
	std::ifstream f(to_path(source), std::ios::binary);
	if (f) {
		std::string line;
		while (std::getline(f, line)) {
			if (!line.empty() && line.back() == '\r') line.pop_back();
			const std::size_t eq = line.find('=');
			if (eq == std::string::npos) continue;
			kv[line.substr(0, eq)] = line.substr(eq + 1);
		}
	}

	auto path_if = [&](const char* key, std::string& dst) {
		const auto it = kv.find(key);
		if (it != kv.end() && !it->second.empty()) dst = unescape(it->second);
	};
	path_if("models_dir", c.models_dir);
	path_if("voices_dir", c.voices_dir);
	path_if("output_dir", c.output_dir);
	path_if("raw_dir", c.raw_dir);
	path_if("rvc_root", c.rvc_root);
	path_if("rvc_train_media", c.rvc_train_media);
	path_if("rvc_train_base_model", c.rvc_train_base_model);
	path_if("rvc_train_discriminator_base", c.rvc_train_discriminator_base);
	path_if("rvc_train_dataset", c.rvc_train_dataset);
	path_if("rvc_train_output", c.rvc_train_output);
	path_if("rvc_model", c.rvc_model);
	path_if("rvc_index", c.rvc_index);
	path_if("whisper_model", c.whisper_model);
	path_if("vad_model", c.vad_model);
	path_if("ctc_model", c.ctc_model);
	path_if("ctc_vocab", c.ctc_vocab);
	path_if("gsv_root", c.gsv_root);
	path_if("gsv_models", c.gsv_models);
	path_if("gsv_frontend", c.gsv_frontend);
	path_if("gsv_uvr", c.gsv_uvr);
	path_if("gsv_training_base", c.gsv_training_base);
	path_if("gsv_gpt_weights", c.gsv_gpt_weights);
	path_if("gsv_sovits_weights", c.gsv_sovits_weights);
	path_if("gsv_sovits_base", c.gsv_sovits_base);
	path_if("gsv_ref_wav", c.gsv_ref_wav);
	path_if("gsv_ref_text", c.gsv_ref_text);
	path_if("gsv_text", c.gsv_text);
	if (const auto it = kv.find("segment_asr"); it != kv.end()) c.segment_asr = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("recover_missed"); it != kv.end())
		c.recover_missed = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("min_confidence"); it != kv.end())
		c.min_confidence = std::atof(it->second.c_str());
	if (const auto it = kv.find("aligner"); it != kv.end() && !it->second.empty()) c.aligner = unescape(it->second);
	for (auto [key, field] : {std::pair{"uvr_device", &c.uvr_device}, std::pair{"denoise_device", &c.denoise_device}}) {
		if (const auto it = kv.find(key); it != kv.end())
			*field = std::clamp(std::atoi(it->second.c_str()), 0, 2);
	}
	if (const auto it = kv.find("asr_gpu"); it != kv.end()) c.asr_gpu = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("slice_preset"); it != kv.end()) c.slice_preset = unescape(it->second);
	if (const auto it = kv.find("gen_preset"); it != kv.end()) c.gen_preset = unescape(it->second);
	if (const auto it = kv.find("strict_quality"); it != kv.end())
		c.strict_quality = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("vad_padding"); it != kv.end()) c.vad_padding = std::atof(it->second.c_str());
	if (const auto it = kv.find("vad_min_gap"); it != kv.end()) c.vad_min_gap = std::atof(it->second.c_str());
	if (const auto it = kv.find("vad_min_speech"); it != kv.end())
		c.vad_min_speech = std::atof(it->second.c_str());
	if (const auto it = kv.find("vad_preset"); it != kv.end() && !it->second.empty())
		c.vad_preset = unescape(it->second);
	else
		c.vad_preset = infer_vad_preset(c);   // 旧配置文件没这一项：按数值反推
	// 旧版标准档 vad_min_gap=0.15 会把短句间 0.15~0.20s 停顿合并成一个岛，DP 只能匹配其中一句；
	// 标准档迁移到 0.10s。自定义/严格档保持用户值。
	if (c.vad_preset == "standard" && std::fabs(c.vad_min_gap - 0.15) < 1e-6)
		c.vad_min_gap = 0.10;
	if (const auto it = kv.find("steps"); it != kv.end()) c.steps = std::atoi(it->second.c_str());
	if (const auto it = kv.find("guidance"); it != kv.end()) c.guidance = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("method"); it != kv.end()) c.method = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("encoder"); it != kv.end()) c.encoder = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("light_theme"); it != kv.end()) c.light_theme = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("font_scale"); it != kv.end()) c.font_scale = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_pitch"); it != kv.end()) c.rvc_pitch = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_batch_output_dir"); it != kv.end())
		c.rvc_batch_output_dir = unescape(it->second);
	if (const auto it = kv.find("rvc_index_rate"); it != kv.end())
		c.rvc_index_rate = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_protect"); it != kv.end())
		c.rvc_protect = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_rms_mix"); it != kv.end())
		c.rvc_rms_mix = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_resample_sr"); it != kv.end())
		c.rvc_resample_sr = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_sid"); it != kv.end()) c.rvc_sid = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_f0_method"); it != kv.end())
		c.rvc_f0_method = std::clamp(std::atoi(it->second.c_str()), 0, 2);
	if (const auto it = kv.find("rvc_output_format"); it != kv.end())
		c.rvc_output_format = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_bitrate"); it != kv.end())
		c.rvc_bitrate = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_use_fp16"); it != kv.end() && !it->second.empty()) {
		// 三态字符串；旧存档是 0/1（bool），按显式语义迁移为 off/on
		const std::string& value = it->second;
		if (value == "auto" || value == "on" || value == "off") c.rvc_use_fp16 = value;
		else if (value == "0" || value == "1") c.rvc_use_fp16 = value == "1" ? "on" : "off";
		else c.rvc_use_fp16 = "auto";   // 其它坏值 → auto（官方规则）
	}
	if (const auto it = kv.find("rvc_device_index"); it != kv.end())
		c.rvc_device_index = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_seed"); it != kv.end()) c.rvc_seed = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_x_pad"); it != kv.end()) c.rvc_x_pad = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_x_query"); it != kv.end()) c.rvc_x_query = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_x_center"); it != kv.end()) c.rvc_x_center = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_x_max"); it != kv.end()) c.rvc_x_max = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_epochs"); it != kv.end())
		c.rvc_train_epochs = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_batch"); it != kv.end())
		c.rvc_train_batch = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_lr"); it != kv.end())
		c.rvc_train_lr = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_train_max_minutes"); it != kv.end())
		c.rvc_train_max_minutes = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_max_segments"); it != kv.end())
		c.rvc_train_max_segments = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_device"); it != kv.end())
		c.rvc_train_device = std::clamp(std::atoi(it->second.c_str()), 0, 2);
	if (const auto it = kv.find("rvc_train_f0_method"); it != kv.end())
		c.rvc_train_f0_method = std::atoi(it->second.c_str()) == 1 ? 1 : 0;
	if (const auto it = kv.find("rvc_train_feature_devices"); it != kv.end()) c.rvc_train_feature_devices = it->second;
	if (const auto it = kv.find("rvc_train_pitch_devices"); it != kv.end()) c.rvc_train_pitch_devices = it->second;
	if (const auto it = kv.find("rvc_train_use_gan"); it != kv.end())
		c.rvc_train_use_gan = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_build_index"); it != kv.end())
		c.rvc_train_build_index = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_hf_teacher"); it != kv.end())
		c.rvc_train_hf_teacher = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_hf_weight"); it != kv.end())
		c.rvc_train_hf_weight = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_train_official_slicer"); it != kv.end())
		c.rvc_train_official_slicer = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_resume"); it != kv.end())
		c.rvc_train_resume = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_grad_clip"); it != kv.end())
		c.rvc_train_grad_clip = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_grad_clip_value"); it != kv.end())
		c.rvc_train_grad_clip_value = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_train_use_amp"); it != kv.end())
		c.rvc_train_use_amp = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_cache_device"); it != kv.end())
		c.rvc_train_cache_device = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_cache_max_mb"); it != kv.end())
		c.rvc_train_cache_max_mb = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_save_every"); it != kv.end())
		c.rvc_train_save_every = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_save_latest"); it != kv.end())
		c.rvc_train_save_latest = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_save_weights"); it != kv.end())
		c.rvc_train_save_weights = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rvc_train_amp_init_scale"); it != kv.end())
		c.rvc_train_amp_init_scale = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rvc_train_amp_mode"); it != kv.end())
		c.rvc_train_amp_mode = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_dataset_mode"); it != kv.end())
		c.rvc_train_dataset_mode = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rvc_train_speaker_id"); it != kv.end())
		c.rvc_train_speaker_id = std::clamp(std::atoi(it->second.c_str()), 0, 109);
	if (const auto it = kv.find("rvc_device"); it != kv.end())
		c.rvc_device = std::clamp(std::atoi(it->second.c_str()), 0, 3);
	// —— RVC 实时变声页（rt_*；对齐官方 realtime_gui.py::GUIConfig）——
	path_if("rt_model", c.rt_model);
	path_if("rt_index", c.rt_index);
	path_if("rt_hostapi", c.rt_hostapi);
	path_if("rt_input_device", c.rt_input_device);
	path_if("rt_output_device", c.rt_output_device);
	if (const auto it = kv.find("rt_wasapi_exclusive"); it != kv.end())
		c.rt_wasapi_exclusive = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rt_sr_mode"); it != kv.end())
		c.rt_sr_mode = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("rt_pitch"); it != kv.end()) c.rt_pitch = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rt_formant"); it != kv.end())
		c.rt_formant = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rt_f0_method"); it != kv.end())
		c.rt_f0_method = std::atoi(it->second.c_str());
	if (const auto it = kv.find("rt_index_rate"); it != kv.end())
		c.rt_index_rate = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rt_rms_mix"); it != kv.end())
		c.rt_rms_mix = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rt_protect"); it != kv.end())
		c.rt_protect = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rt_block_time"); it != kv.end())
		c.rt_block_time = std::atof(it->second.c_str());
	if (const auto it = kv.find("rt_threshold"); it != kv.end())
		c.rt_threshold = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("rt_crossfade"); it != kv.end())
		c.rt_crossfade = std::atof(it->second.c_str());
	if (const auto it = kv.find("rt_extra_time"); it != kv.end())
		c.rt_extra_time = std::atof(it->second.c_str());
	if (const auto it = kv.find("rt_i_noise_reduce"); it != kv.end())
		c.rt_i_noise_reduce = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rt_o_noise_reduce"); it != kv.end())
		c.rt_o_noise_reduce = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("rt_mode"); it != kv.end())
		c.rt_mode = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("gsv_lang"); it != kv.end() && !it->second.empty()) c.gsv_lang = unescape(it->second);
	if (const auto it = kv.find("gsv_ref_lang"); it != kv.end()) c.gsv_ref_lang = unescape(it->second);
	if (const auto it = kv.find("gsv_split"); it != kv.end() && !it->second.empty()) c.gsv_split = unescape(it->second);
	if (const auto it = kv.find("gsv_version"); it != kv.end()) c.gsv_version = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("gsv_seed"); it != kv.end()) c.gsv_seed = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_speed"); it != kv.end())
		c.gsv_speed = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_top_k"); it != kv.end()) c.gsv_top_k = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_top_p"); it != kv.end())
		c.gsv_top_p = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_temperature"); it != kv.end())
		c.gsv_temperature = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_repetition_penalty"); it != kv.end())
		c.gsv_repetition_penalty = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_fragment_interval"); it != kv.end())
		c.gsv_fragment_interval = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_sample_steps"); it != kv.end())
		c.gsv_sample_steps = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_cfg_rate"); it != kv.end())
		c.gsv_cfg_rate = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_use_fp16"); it != kv.end() && !it->second.empty())
		c.gsv_use_fp16 = unescape(it->second);
	if (const auto it = kv.find("gsv_device"); it != kv.end())
		c.gsv_device = std::atoi(it->second.c_str()) != 0 ? 1 : 0;
	if (const auto it = kv.find("gsv_batch_size"); it != kv.end())
		c.gsv_batch_size = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_batch_threshold"); it != kv.end())
		c.gsv_batch_threshold = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_split_bucket"); it != kv.end())
		c.gsv_split_bucket = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("gsv_semantic_streaming"); it != kv.end())
		c.gsv_semantic_streaming = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("gsv_return_fragment"); it != kv.end())
		c.gsv_return_fragment = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("gsv_cache_dit_mode"); it != kv.end() && !it->second.empty())
		c.gsv_cache_dit_mode = unescape(it->second);
	if (const auto it = kv.find("gsv_cache_dit_fn"); it != kv.end())
		c.gsv_cache_dit_fn = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_cache_dit_threshold"); it != kv.end())
		c.gsv_cache_dit_threshold = static_cast<float>(std::atof(it->second.c_str()));
	if (const auto it = kv.find("gsv_cache_dit_warmup"); it != kv.end())
		c.gsv_cache_dit_warmup = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_cache_dit_downsample"); it != kv.end())
		c.gsv_cache_dit_downsample = std::atoi(it->second.c_str());
	if (const auto it = kv.find("gsv_use_flash_attention"); it != kv.end())
		c.gsv_use_flash_attention = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("gsv_use_cuda_graph"); it != kv.end())
		c.gsv_use_cuda_graph = std::atoi(it->second.c_str()) != 0;
	if (const auto it = kv.find("script"); it != kv.end()) c.script = unescape(it->second);
	if (const auto it = kv.find("selected_voice"); it != kv.end()) c.selected_voice = unescape(it->second);

	// GSV 采样参数的取值范围（坏存档/手改 settings.ini 时回落到默认值附近）
	c.gsv_top_k = std::clamp(c.gsv_top_k, 1, 100);
	c.gsv_top_p = std::clamp(c.gsv_top_p, 0.1f, 1.0f);
	c.gsv_temperature = std::clamp(c.gsv_temperature, 0.5f, 2.0f);
	c.gsv_repetition_penalty = std::clamp(c.gsv_repetition_penalty, 1.0f, 2.0f);
	c.gsv_fragment_interval = std::clamp(c.gsv_fragment_interval, 0.0f, 1.0f);
	// CFM 变体只有「默认 / 已导出」两类；UI 下拉只提供 0/4/8/16/32 与 -1/0/1.0/1.3
	if (c.gsv_sample_steps != 4 && c.gsv_sample_steps != 8 && c.gsv_sample_steps != 16 &&
		c.gsv_sample_steps != 32)
		c.gsv_sample_steps = 0;
	if (!(c.gsv_cfg_rate < 0.0f) && c.gsv_cfg_rate != 0.0f && c.gsv_cfg_rate != 1.0f && c.gsv_cfg_rate != 1.3f)
		c.gsv_cfg_rate = -1.0f;
	// 持久化开关的坏值回退（旧 settings.ini 无这些键时保持结构体默认 = 现有行为）
	if (c.gsv_use_fp16 != "auto" && c.gsv_use_fp16 != "on" && c.gsv_use_fp16 != "off") c.gsv_use_fp16 = "auto";
	if (!(c.rvc_train_grad_clip_value > 0.0f) || c.rvc_train_grad_clip_value > 100.0f)
		c.rvc_train_grad_clip_value = 1.0f;
	// 训练性能缓存预算：0=不限；负值/超大值回退默认 2048MB（防手改 settings.ini）
	if (c.rvc_train_cache_max_mb < 0 || c.rvc_train_cache_max_mb > 65536) c.rvc_train_cache_max_mb = 2048;
	// RVC 输出格式/码率（手改 settings.ini 的坏值回退默认）
	if (c.rvc_f0_method < 0 || c.rvc_f0_method > 2) c.rvc_f0_method = 0;
	if (c.rvc_output_format < 0 || c.rvc_output_format > 5) c.rvc_output_format = 0;
	if (c.rvc_bitrate < 32 || c.rvc_bitrate > 512) c.rvc_bitrate = 192;
	if (c.steps < 8) c.steps = 32;
	if (c.guidance <= 0.0f) c.guidance = 4.0f;
	if (c.font_scale < 0.7f || c.font_scale > 1.5f) c.font_scale = 1.0f;
	// —— 坏值回退（手改 settings.ini / 旧存档；范围与 GUI 控件一致，见 INTEGRATION §4.3）——
	c.rvc_sid = std::max(0, c.rvc_sid);
	c.rvc_index_rate = std::clamp(c.rvc_index_rate, 0.0f, 1.0f);
	c.rvc_protect = std::clamp(c.rvc_protect, 0.0f, 0.5f);
	c.rvc_rms_mix = std::clamp(c.rvc_rms_mix, 0.0f, 1.0f);
	c.rvc_resample_sr = std::clamp(c.rvc_resample_sr, 0, 48000);
	if (c.rvc_use_fp16 != "auto" && c.rvc_use_fp16 != "on" && c.rvc_use_fp16 != "off") c.rvc_use_fp16 = "auto";
	c.rvc_device_index = std::clamp(c.rvc_device_index, 0, 15);
	c.rvc_seed = std::clamp(c.rvc_seed, -1, 999999);   // GUI 滑条 0..999999；-1 = 不固定
	for (int* x : {&c.rvc_x_pad, &c.rvc_x_query, &c.rvc_x_center, &c.rvc_x_max}) {
		if (*x < -1 || *x > 200) *x = -1;   // -1 = 自动档；越界回退自动
	}
	// —— RVC 实时变声页坏值回退（范围与官方 realtime_gui 滑条一致）——
	c.rt_pitch = std::clamp(c.rt_pitch, -16, 16);            // 官方 pitch 滑条 -16..16
	if (!(c.rt_formant >= -2.0f) || !(c.rt_formant <= 2.0f) || std::isnan(c.rt_formant))
		c.rt_formant = 0.0f;                                  // 官方 formant -2..2
	if (c.rt_f0_method < 0 || c.rt_f0_method > 2) c.rt_f0_method = 0;   // rmvpe/pm/fcpe
	c.rt_index_rate = std::clamp(c.rt_index_rate, 0.0f, 1.0f);
	c.rt_rms_mix = std::clamp(c.rt_rms_mix, 0.0f, 1.0f);
	c.rt_protect = std::clamp(c.rt_protect, 0.0f, 0.5f);
	if (!(c.rt_block_time >= 0.02) || !(c.rt_block_time <= 1.5)) c.rt_block_time = 0.25;
	c.rt_threshold = std::clamp(c.rt_threshold, -60.0f, 0.0f);
	if (!(c.rt_crossfade >= 0.01) || !(c.rt_crossfade <= 0.15)) c.rt_crossfade = 0.05;
	if (!(c.rt_extra_time >= 0.05) || !(c.rt_extra_time <= 5.0)) c.rt_extra_time = 2.5;
	c.rt_mode = std::clamp(c.rt_mode, 0, 1);
	if (c.rt_hostapi.empty()) c.rt_hostapi = "WASAPI";
	if (c.rt_hostapi != "WASAPI" && c.rt_hostapi != "ASIO" && c.rt_hostapi != "MME" &&
	    c.rt_hostapi != "DirectSound" && c.rt_hostapi != "WDM-KS") c.rt_hostapi = "WASAPI";
	c.rt_sr_mode = std::clamp(c.rt_sr_mode, 0, 1);
	c.rvc_train_epochs = std::clamp(c.rvc_train_epochs, 1, 1200);
	c.rvc_train_batch = std::clamp(c.rvc_train_batch, 1, 40);
	c.rvc_train_lr = std::clamp(c.rvc_train_lr, 1e-8f, 1e-2f);
	c.rvc_train_max_minutes = std::clamp(c.rvc_train_max_minutes, 0, 1440);
	c.rvc_train_max_segments = std::clamp(c.rvc_train_max_segments, 0, 100000);
	c.rvc_train_hf_weight = std::clamp(c.rvc_train_hf_weight, 0.0f, 100.0f);
	c.rvc_train_save_every = std::clamp(c.rvc_train_save_every, 1, 50);
	if (!(c.rvc_train_amp_init_scale >= 1.0f) || c.rvc_train_amp_init_scale > 16777216.0f)
		c.rvc_train_amp_init_scale = 65536.0f;
	c.rvc_train_amp_mode = std::clamp(c.rvc_train_amp_mode, 0, 2);
	c.rvc_train_dataset_mode = std::clamp(c.rvc_train_dataset_mode, 0, 3);
	c.gsv_seed = std::clamp(c.gsv_seed, 0, 999999);
	c.gsv_speed = std::clamp(c.gsv_speed, 0.5f, 2.0f);
	c.gsv_batch_size = std::clamp(c.gsv_batch_size, 1, 16);
	c.gsv_batch_threshold = std::clamp(c.gsv_batch_threshold, 0.0f, 1.0f);
	c.gsv_cache_dit_fn = std::clamp(c.gsv_cache_dit_fn, -1, 64);
	if (!(c.gsv_cache_dit_threshold >= 0.0f) || c.gsv_cache_dit_threshold > 10.0f)
		c.gsv_cache_dit_threshold = 0.02f;
	c.gsv_cache_dit_warmup = std::clamp(c.gsv_cache_dit_warmup, 0, 512);
	c.gsv_cache_dit_downsample = std::clamp(c.gsv_cache_dit_downsample, 1, 64);
	if (c.gsv_cache_dit_mode != "off" && c.gsv_cache_dit_mode != "auto" && c.gsv_cache_dit_mode != "f4" &&
		c.gsv_cache_dit_mode != "f8" && c.gsv_cache_dit_mode != "f16")
		c.gsv_cache_dit_mode = "off";
	// —— 模型加载：手动路径失效时回退到自动探测结果，避免拿坏路径去加载 ——
	const auto fix_dir = [&](std::string& value, const std::string& fallback_path) {
		if (!value.empty() && !is_directory(value)) value = fallback_path;
	};
	const auto fix_file = [&](std::string& value, const std::string& fallback_path) {
		if (!value.empty() && (!path_exists(value) || is_directory(value))) value = fallback_path;
	};
	// Only remap known defaults from the old settings file. A new explicit
	// choice of the same path in config/settings.ini must survive restart.
	if (migrate) {
		const auto old_root = kv.contains("root") ? unescape(kv.at("root")) : c.root;
		const auto migrate_default = [&](std::string& value, const std::string& old, const std::string& next) {
			if (value == path_join(old_root, old) || value == path_join(c.root, old)) value = next;
		};
		const auto gsv_version = c.gsv_version == 1 ? "v5dev" : "v5turbo";
		for (const std::string prefix : {"out/models/", "gsv_cpp/out/models/"}) {
			migrate_default(c.gsv_models, prefix + gsv_version, auto_gsv_models(c.gsv_version));
			migrate_default(c.gsv_frontend, prefix + "frontend", fallback.gsv_frontend);
			migrate_default(c.gsv_uvr, prefix + "uvr", fallback.gsv_uvr);
		}
		migrate_default(c.output_dir, "out/output_audio", fallback.output_dir);
		migrate_default(c.raw_dir, "audio_text/raw", fallback.raw_dir);
		migrate_default(c.voices_dir, "audio_text/voices", fallback.voices_dir);
		migrate_default(c.rvc_train_dataset, "out/rvc_train/dataset", fallback.rvc_train_dataset);
		migrate_default(c.rvc_train_output, "out/rvc_train/models", fallback.rvc_train_output);
		migrate_default(c.models_dir, "exported_models/longcat_3.5b", fallback.models_dir);
		migrate_default(c.whisper_model, "downloaded_models/whisper/ggml-large-v3.bin", fallback.whisper_model);
		migrate_default(c.vad_model, "downloaded_models/silero/silero_vad.jit", fallback.vad_model);
		migrate_default(c.ctc_model, "downloaded_models/wav2vec2/wav2vec2_zh_traced.pt", fallback.ctc_model);
		migrate_default(c.ctc_vocab, "downloaded_models/wav2vec2/vocab.json", fallback.ctc_vocab);
	}
	fix_dir(c.raw_dir, fallback.raw_dir);
	fix_dir(c.gsv_root, fallback.gsv_root);
	if (!kv.contains("gsv_models") || kv.at("gsv_models").empty() || !is_directory(c.gsv_models)) c.gsv_models = auto_gsv_models(c.gsv_version);
	fix_dir(c.gsv_frontend, fallback.gsv_frontend);
	fix_dir(c.gsv_uvr, fallback.gsv_uvr);
	fix_dir(c.gsv_training_base, fallback.gsv_training_base);
	fix_dir(c.models_dir, fallback.models_dir);
	fix_dir(c.voices_dir, fallback.voices_dir);
	fix_file(c.whisper_model, fallback.whisper_model);
	fix_file(c.vad_model, fallback.vad_model);
	fix_file(c.ctc_model, fallback.ctc_model);
	if (!kv.contains("ctc_vocab") || !path_exists(c.ctc_vocab) || is_directory(c.ctc_vocab)) {
		const auto adjacent = path_join(path_parent(c.ctc_model), "vocab.json");
		c.ctc_vocab = path_exists(adjacent) ? adjacent : fallback.ctc_vocab;
	}
	fix_dir(c.rvc_root, fallback.rvc_root);
	if (!kv.contains("rvc_train_output") || kv.at("rvc_train_output").empty())
		c.rvc_train_output = c.rvc_model_output_dir();
	if (!kv.contains("rvc_model") || !path_exists(c.rvc_model) || is_directory(c.rvc_model))
		c.rvc_model = rvc_model_at(c.rvc_root);
	if (!kv.contains("rvc_index") || !path_exists(c.rvc_index) || is_directory(c.rvc_index))
		c.rvc_index = rvc_index_at(c.rvc_root);
	return c;
}

bool AppConfig::save() const {
	if (root.empty()) return false;
	ensure_directory(path_parent(settings_path()));
	std::ostringstream out;
	out << "root=" << escape(root) << '\n'
	    << "models_dir=" << escape(models_dir) << '\n'
	    << "voices_dir=" << escape(voices_dir) << '\n'
	    << "output_dir=" << escape(output_dir) << '\n'
	    << "raw_dir=" << escape(raw_dir) << '\n'
	    << "whisper_model=" << escape(whisper_model) << '\n'
	    << "vad_model=" << escape(vad_model) << '\n'
	    << "ctc_model=" << escape(ctc_model) << '\n'
	    << "ctc_vocab=" << escape(ctc_vocab) << '\n'
	    << "segment_asr=" << (segment_asr ? 1 : 0) << '\n'
	    << "recover_missed=" << (recover_missed ? 1 : 0) << '\n'
	    << "min_confidence=" << min_confidence << '\n'
	    << "aligner=" << escape(aligner) << '\n'
	    << "uvr_device=" << uvr_device << '\n'
	    << "denoise_device=" << denoise_device << '\n'
	    << "asr_gpu=" << (asr_gpu ? 1 : 0) << '\n'
	    << "strict_quality=" << (strict_quality ? 1 : 0) << '\n'
	    << "slice_preset=" << escape(slice_preset) << '\n'
	    << "vad_preset=" << escape(vad_preset) << '\n'
	    << "gen_preset=" << escape(gen_preset) << '\n'
	    << "vad_padding=" << vad_padding << '\n'
	    << "vad_min_gap=" << vad_min_gap << '\n'
	    << "vad_min_speech=" << vad_min_speech << '\n'
	    << "steps=" << steps << '\n'
	    << "guidance=" << guidance << '\n'
	    << "method=" << method << '\n'
	    << "encoder=" << encoder << '\n'
	    << "light_theme=" << (light_theme ? 1 : 0) << '\n'
	    << "font_scale=" << font_scale << '\n'
	    << "rvc_root=" << escape(rvc_root) << '\n'
	    << "rvc_model=" << escape(rvc_model) << '\n'
	    << "rvc_index=" << escape(rvc_index) << '\n'
	    << "rvc_batch_output_dir=" << escape(rvc_batch_output_dir) << '\n'
	    << "rvc_pitch=" << rvc_pitch << '\n'
	    << "rvc_index_rate=" << rvc_index_rate << '\n'
	    << "rvc_protect=" << rvc_protect << '\n'
	    << "rvc_rms_mix=" << rvc_rms_mix << '\n'
	    << "rvc_resample_sr=" << rvc_resample_sr << '\n'
	    << "rvc_sid=" << rvc_sid << '\n'
	    << "rvc_f0_method=" << rvc_f0_method << '\n'
	    << "rvc_output_format=" << rvc_output_format << '\n'
	    << "rvc_bitrate=" << rvc_bitrate << '\n'
	    << "rvc_use_fp16=" << escape(rvc_use_fp16) << '\n'
	    << "rvc_device=" << rvc_device << '\n'
	    << "rvc_device_index=" << rvc_device_index << '\n'
	    << "rvc_seed=" << rvc_seed << '\n'
	    << "rvc_x_pad=" << rvc_x_pad << '\n'
	    << "rvc_x_query=" << rvc_x_query << '\n'
	    << "rvc_x_center=" << rvc_x_center << '\n'
	    << "rvc_x_max=" << rvc_x_max << '\n'
	    << "rt_model=" << escape(rt_model) << '\n'
	    << "rt_index=" << escape(rt_index) << '\n'
	    << "rt_hostapi=" << escape(rt_hostapi) << '\n'
	    << "rt_wasapi_exclusive=" << (rt_wasapi_exclusive ? 1 : 0) << '\n'
	    << "rt_input_device=" << escape(rt_input_device) << '\n'
	    << "rt_output_device=" << escape(rt_output_device) << '\n'
	    << "rt_sr_mode=" << rt_sr_mode << '\n'
	    << "rt_pitch=" << rt_pitch << '\n'
	    << "rt_formant=" << rt_formant << '\n'
	    << "rt_f0_method=" << rt_f0_method << '\n'
	    << "rt_index_rate=" << rt_index_rate << '\n'
	    << "rt_rms_mix=" << rt_rms_mix << '\n'
	    << "rt_protect=" << rt_protect << '\n'
	    << "rt_block_time=" << rt_block_time << '\n'
	    << "rt_threshold=" << rt_threshold << '\n'
	    << "rt_crossfade=" << rt_crossfade << '\n'
	    << "rt_extra_time=" << rt_extra_time << '\n'
	    << "rt_i_noise_reduce=" << (rt_i_noise_reduce ? 1 : 0) << '\n'
	    << "rt_o_noise_reduce=" << (rt_o_noise_reduce ? 1 : 0) << '\n'
	    << "rt_mode=" << rt_mode << '\n'
	    << "rvc_train_media=" << escape(rvc_train_media) << '\n'
	    << "rvc_train_base_model=" << escape(rvc_train_base_model) << '\n'
	    << "rvc_train_discriminator_base=" << escape(rvc_train_discriminator_base) << '\n'
	    << "rvc_train_dataset=" << escape(rvc_train_dataset) << '\n'
	    << "rvc_train_output=" << escape(rvc_train_output) << '\n'
	    << "rvc_train_epochs=" << rvc_train_epochs << '\n'
	    << "rvc_train_batch=" << rvc_train_batch << '\n'
	    << "rvc_train_lr=" << rvc_train_lr << '\n'
	    << "rvc_train_max_minutes=" << rvc_train_max_minutes << '\n'
	    << "rvc_train_max_segments=" << rvc_train_max_segments << '\n'
	    << "rvc_train_device=" << rvc_train_device << '\n'
	    << "rvc_train_f0_method=" << rvc_train_f0_method << '\n'
	    << "rvc_train_feature_devices=" << rvc_train_feature_devices << '\n'
	    << "rvc_train_pitch_devices=" << rvc_train_pitch_devices << '\n'
	    << "rvc_train_use_gan=" << (rvc_train_use_gan ? 1 : 0) << '\n'
	    << "rvc_train_build_index=" << (rvc_train_build_index ? 1 : 0) << '\n'
	    << "rvc_train_hf_teacher=" << (rvc_train_hf_teacher ? 1 : 0) << '\n'
	    << "rvc_train_hf_weight=" << rvc_train_hf_weight << '\n'
	    << "rvc_train_official_slicer=" << (rvc_train_official_slicer ? 1 : 0) << '\n'
	    << "rvc_train_resume=" << (rvc_train_resume ? 1 : 0) << '\n'
	    << "rvc_train_grad_clip=" << (rvc_train_grad_clip ? 1 : 0) << '\n'
	    << "rvc_train_grad_clip_value=" << rvc_train_grad_clip_value << '\n'
	    << "rvc_train_use_amp=" << (rvc_train_use_amp ? 1 : 0) << '\n'
	    << "rvc_train_cache_device=" << (rvc_train_cache_device ? 1 : 0) << '\n'
	    << "rvc_train_cache_max_mb=" << rvc_train_cache_max_mb << '\n'
	    << "rvc_train_save_every=" << rvc_train_save_every << '\n'
	    << "rvc_train_save_latest=" << (rvc_train_save_latest ? 1 : 0) << '\n'
	    << "rvc_train_save_weights=" << (rvc_train_save_weights ? 1 : 0) << '\n'
	    << "rvc_train_amp_init_scale=" << rvc_train_amp_init_scale << '\n'
	    << "rvc_train_amp_mode=" << rvc_train_amp_mode << '\n'
	    << "rvc_train_dataset_mode=" << rvc_train_dataset_mode << '\n'
	    << "rvc_train_speaker_id=" << rvc_train_speaker_id << '\n'
	    << "gsv_root=" << escape(gsv_root) << '\n'
	    << "gsv_models=" << escape(gsv_models) << '\n'
	    << "gsv_frontend=" << escape(gsv_frontend) << '\n'
	    << "gsv_uvr=" << escape(gsv_uvr) << '\n'
	    << "gsv_training_base=" << escape(gsv_training_base) << '\n'
	    << "gsv_gpt_weights=" << escape(gsv_gpt_weights) << '\n'
	    << "gsv_sovits_weights=" << escape(gsv_sovits_weights) << '\n'
	    << "gsv_sovits_base=" << escape(gsv_sovits_base) << '\n'
	    << "gsv_ref_wav=" << escape(gsv_ref_wav) << '\n'
	    << "gsv_ref_text=" << escape(gsv_ref_text) << '\n'
	    << "gsv_text=" << escape(gsv_text) << '\n'
	    << "gsv_lang=" << escape(gsv_lang) << '\n'
	    << "gsv_ref_lang=" << escape(gsv_ref_lang) << '\n'
	    << "gsv_split=" << escape(gsv_split) << '\n'
	    << "gsv_version=" << gsv_version << '\n'
	    << "gsv_seed=" << gsv_seed << '\n'
	    << "gsv_speed=" << gsv_speed << '\n'
	    << "gsv_top_k=" << gsv_top_k << '\n'
	    << "gsv_top_p=" << gsv_top_p << '\n'
	    << "gsv_temperature=" << gsv_temperature << '\n'
	    << "gsv_repetition_penalty=" << gsv_repetition_penalty << '\n'
	    << "gsv_fragment_interval=" << gsv_fragment_interval << '\n'
	    << "gsv_sample_steps=" << gsv_sample_steps << '\n'
	    << "gsv_cfg_rate=" << gsv_cfg_rate << '\n'
	    << "gsv_use_fp16=" << escape(gsv_use_fp16) << '\n'
	    << "gsv_device=" << gsv_device << '\n'
	    << "gsv_batch_size=" << gsv_batch_size << '\n'
	    << "gsv_batch_threshold=" << gsv_batch_threshold << '\n'
	    << "gsv_split_bucket=" << (gsv_split_bucket ? 1 : 0) << '\n'
	    << "gsv_semantic_streaming=" << (gsv_semantic_streaming ? 1 : 0) << '\n'
	    << "gsv_return_fragment=" << (gsv_return_fragment ? 1 : 0) << '\n'
	    << "gsv_cache_dit_mode=" << escape(gsv_cache_dit_mode) << '\n'
	    << "gsv_cache_dit_fn=" << gsv_cache_dit_fn << '\n'
	    << "gsv_cache_dit_threshold=" << gsv_cache_dit_threshold << '\n'
	    << "gsv_cache_dit_warmup=" << gsv_cache_dit_warmup << '\n'
	    << "gsv_cache_dit_downsample=" << gsv_cache_dit_downsample << '\n'
	    << "gsv_use_flash_attention=" << (gsv_use_flash_attention ? 1 : 0) << '\n'
	    << "gsv_use_cuda_graph=" << (gsv_use_cuda_graph ? 1 : 0) << '\n'
	    << "selected_voice=" << escape(selected_voice) << '\n'
	    << "script=" << escape(script) << '\n';
	return write_text_file(settings_path(), out.str());
}

} // namespace voc
