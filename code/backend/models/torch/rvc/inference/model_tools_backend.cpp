module;
#include <torch/types.h>

module voc.rvc.model_tools.backend;
import std;
import rvc.io;
import voc.foundation.paths;

extern "C++" {
namespace voc::rvc_model_tools {

std::expected<SpeakerMetadata, std::string> read_speaker_metadata(const std::string& model_path) {
	auto checkpoint = rvc::io::load_checkpoint(to_path(model_path));
	if (!checkpoint) return std::unexpected(checkpoint.error());
	SpeakerMetadata metadata;
	const std::int64_t count = rvc::io::speaker_count(*checkpoint);
	metadata.speaker_count = count;
	for (const auto& entry : rvc::io::parse_speaker_info(*checkpoint, count)) {
		metadata.speakers.push_back(SpeakerEntry{entry.id, entry.name});
	}
	return metadata;
}

std::expected<void, std::string> execute_model_tool(const ToolRequest& request) {
	switch (request.kind) {
	case ToolKind::Merge: {
		rvc::io::MergeOptions options;
		options.alpha = request.alpha;
		if (request.version) options.version = *request.version;
		if (request.sample_rate) options.sr = *request.sample_rate;
		if (request.f0) options.f0 = *request.f0;
		options.info = request.info;
		options.force = request.force;
		options.stop = request.stop;
		auto merged = rvc::io::merge_models(to_path(request.model_a), to_path(request.model_b),
			to_path(request.output), options);
		if (!merged) return std::unexpected(merged.error());
		return {};
	}
	case ToolKind::ExtractSmall: {
		rvc::io::ExtractOptions options;
		if (request.version) options.version = *request.version;
		if (request.sample_rate) options.sr = *request.sample_rate;
		if (request.f0) options.f0 = *request.f0;
		if (!request.info.empty()) options.info = request.info;
		options.half = request.half;
		options.force = request.force;
		options.stop = request.stop;
		auto extracted = rvc::io::extract_small_model(to_path(request.model_a),
			to_path(request.output), options);
		if (!extracted) return std::unexpected(extracted.error());
		return {};
	}
	case ToolKind::ChangeInfo: {
		auto changed = rvc::io::change_model_info(to_path(request.model_a),
			to_path(request.output), request.info, request.force, request.stop);
		if (!changed) return std::unexpected(changed.error());
		return {};
	}
	}
	return std::unexpected(std::string("未知模型工具操作"));
}

std::expected<std::string, std::string> show_model_info(const std::string& model_path) {
	return rvc::io::show_model_info(to_path(model_path));
}

std::expected<ArtifactInfo, std::string> inspect_model_artifact(const std::string& model_path) {
	auto weights = rvc::io::load_model_weights(to_path(model_path));
	if (!weights) return std::unexpected(weights.error());
	ArtifactInfo info;
	info.weight_count = weights->weight.size();
	info.version = weights->version;
	info.sr = weights->sr;
	info.f0 = weights->f0;
	return info;
}

} // namespace voc::rvc_model_tools

} // extern "C++"