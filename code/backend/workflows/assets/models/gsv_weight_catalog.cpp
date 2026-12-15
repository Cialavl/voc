import std;
import voc.compute.gsv.synthesis_service;
import voc.workflows.assets.models;

import voc.foundation.paths;

namespace voc::assets {
using voc::inference::gsv_caption;

namespace {
void push_weight_candidate(std::vector<WeightCandidate>& out, const std::string& path, std::string label) {
	if (path.empty()) return;
	for (const WeightCandidate& candidate : out) {
		if (candidate.path == path) return;
	}
	out.push_back({path, std::move(label)});
}

void scan_weight_dir(std::vector<WeightCandidate>& out, const std::string& dir, const char* extension,
	const std::string& prefix) {
	if (!is_directory(dir)) return;
	for (const auto& entry : list_directory(dir)) {
		if (entry.directory || path_extension(entry.name) != extension) continue;
		push_weight_candidate(out, entry.path, prefix + entry.name);
	}
}

} // namespace

std::string pretrained_s2_path(const AppConfig& cfg, int version) {
	const std::string dir = cfg.gsv_training_base.empty()
		? AppConfig::auto_gsv_training_base()
		: cfg.gsv_training_base;
	return path_join(dir, version == 0 ? "s2Gv5turbo.pth" : "s2Gv5dev.pth");
}

std::vector<WeightCandidate> collect_weight_candidates(const AppConfig& cfg, int type) {
	std::vector<WeightCandidate> out;
	out.clear();
	out.push_back({std::string(), gsv_caption("（不指定：用模型包默认权重）")});
	const std::string models_root = is_directory(path_parent(cfg.gsv_models))
		? path_parent(cfg.gsv_models)
		: path_join(cfg.root, "models/gsv");
	const std::string assets = path_join(path_join(cfg.gsv_root, "assets"), "weights");
	const std::string ref_repo = path_join(cfg.root, "GPT-SoVITS");
	for (const auto* version : {"v5turbo", "v5dev"}) {
		const auto folder = std::format("{}_weights_{}", type == 0 ? "GPT" : "SoVITS", version);
		scan_weight_dir(out, path_join(cfg.root, "training/gsv/" + folder), type == 0 ? ".ckpt" : ".pth",
		                "training/gsv/" + folder + "/");
		scan_weight_dir(out, path_join(exe_directory(), folder), type == 0 ? ".ckpt" : ".pth", folder + "/");
	}
	if (type == 0) {
		// GPT S1：模型包目录 + *.ckpt（官方 GPT_weights* 同口径）
		if (is_directory(models_root)) {
			for (const auto& entry : list_directory(models_root)) {
				if (!entry.directory) continue;
				if (path_exists(path_join(entry.path, "t2s.pt")))
					push_weight_candidate(out, entry.path, entry.name + gsv_caption("（模型包 t2s.pt）"));
				scan_weight_dir(out, entry.path, ".ckpt", entry.name + "/");
			}
		}
		scan_weight_dir(out, assets, ".ckpt", "assets/weights/");
		scan_weight_dir(out, path_join(cfg.gsv_root, "GPT_weights_v5turbo"), ".ckpt", "GPT_weights_v5turbo/");
		scan_weight_dir(out, path_join(cfg.gsv_root, "GPT_weights_v5dev"), ".ckpt", "GPT_weights_v5dev/");
		scan_weight_dir(out, path_join(ref_repo, "GPT_weights_v5turbo"), ".ckpt", "GPT_weights_v5turbo/");
		scan_weight_dir(out, path_join(ref_repo, "GPT_weights_v5dev"), ".ckpt", "GPT_weights_v5dev/");
		return out;
	}
	// SoVITS S2 / LoRA 底模：*.pth（models 包目录 + assets/weights + 官方 SoVITS_weights_v5*）
	for (int version = 0; version < 2; ++version) {
		const auto path = pretrained_s2_path(cfg, version);
		if (std::filesystem::is_regular_file(to_path(path)))
			push_weight_candidate(out, path, version == 0 ? gsv_caption("不训练直接推 v5turbo 底模") : gsv_caption("不训练直接推 v5dev 底模"));
	}
	if (is_directory(models_root)) {
		for (const auto& entry : list_directory(models_root)) {
			if (!entry.directory) continue;
			scan_weight_dir(out, entry.path, ".pth", entry.name + "/");
		}
	}
	scan_weight_dir(out, assets, ".pth", "assets/weights/");
	scan_weight_dir(out, path_join(ref_repo, "SoVITS_weights_v5turbo"), ".pth", "SoVITS_weights_v5turbo/");
	scan_weight_dir(out, path_join(cfg.gsv_root, "SoVITS_weights_v5turbo"), ".pth", "SoVITS_weights_v5turbo/");
	scan_weight_dir(out, path_join(cfg.gsv_root, "SoVITS_weights_v5dev"), ".pth", "SoVITS_weights_v5dev/");
	scan_weight_dir(out, path_join(ref_repo, "SoVITS_weights_v5dev"), ".pth", "SoVITS_weights_v5dev/");
	if (type == 2) {
		// LoRA 底模 = 全量 S2；排除官方 07/08 前缀的 LoRA 适配器（gsv_cpp docs §3.27）
		std::vector<WeightCandidate> filtered;
		filtered.push_back(out.front());
		for (const WeightCandidate& candidate : out) {
			if (candidate.path.empty()) continue;
			std::ifstream stream(to_path(candidate.path), std::ios::binary);
			char header[2]{};
			const bool lora = stream.read(header, 2) && header[0] == '0' && (header[1] == '7' || header[1] == '8');
			if (!lora) filtered.push_back(candidate);
		}
		out = std::move(filtered);
	}
	return out;
}

} // namespace voc::assets
