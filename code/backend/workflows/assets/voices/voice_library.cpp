import std;
import voc.audio.buffer.audio_clip;
import voc.longcat.profile;
import voc.workflows.assets.voices.voice_library;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

bool VoiceProfile::can_synthesize() const { return can_synthesize_; }
bool VoiceProfile::can_preview() const { return can_preview_; }
const std::string& VoiceProfile::synthesize_hint() const { return synthesize_hint_; }
const std::string& VoiceProfile::preview_hint() const { return preview_hint_; }
bool VoiceProfile::usable() const { return can_synthesize(); }

void VoiceLibrary::scan(const std::string& voices_dir) {
	voices.clear();
	error.clear();
	if (!is_directory(voices_dir)) {
		error = "音色库目录不存在：" + voices_dir;
		return;
	}
	for (const auto& entry : list_directory(voices_dir)) {
		if (!entry.directory) continue;
		VoiceProfile v;
		v.dir = entry.path;
		v.name = entry.name;

		const std::size_t sep = v.name.find('_');
		v.character = sep == std::string::npos ? v.name : v.name.substr(0, sep);
		v.scene = sep == std::string::npos ? std::string() : v.name.substr(sep + 1);
		std::replace(v.scene.begin(), v.scene.end(), '_', ' ');

		const std::string profile = path_join(v.dir, "profile.pt");
		const std::string audio = path_join(v.dir, "source.wav");
		const std::string source = path_join(v.dir, "source.txt");
		const std::string from = path_join(v.dir, "from.txt");
		v.has_profile = path_exists(profile);
		v.has_audio = path_exists(audio);
		v.has_source_text = path_exists(source);
		if (v.has_audio) v.seconds = wav_duration(audio);
		if (v.has_source_text) v.source_text = trim_copy(read_text_file(source));
		if (path_exists(from)) v.from_text = trim_copy(read_text_file(from));
		// profile.pt 的可读性检查保持轻量：扫描音色库时这里不解析 Torch 张量（那会把推理运行时
		// 拉进资产扫描）；张量级校验发生在生成音色包时（verify_profile）与模型加载时。
		if (v.has_profile) {
			std::error_code ec;
			const auto path = to_path(profile);
			const auto size = std::filesystem::file_size(path, ec);
			if (!ec && size > 0) {
				std::ifstream input(path, std::ios::binary);
				v.profile_readable = static_cast<bool>(input);
			}
		}
		// 与模型加载条件共用同一份纯规则（voc.longcat.profile，审查 R12），避免工作台判定再次漂移。
		voc::longcat::profile::VoiceAssetFacts facts;
		facts.has_profile = v.has_profile;
		facts.profile_readable = v.profile_readable;
		facts.has_source_text = v.has_source_text;
		facts.source_text_empty = v.source_text.empty();
		facts.has_preview_audio = v.has_audio;
		const auto assessment = voc::longcat::profile::assess_voice_assets(facts);
		v.can_synthesize_ = assessment.can_synthesize;
		v.can_preview_ = assessment.can_preview;
		v.synthesize_hint_ = assessment.synthesize_hint;
		v.preview_hint_ = assessment.preview_hint;
		voices.push_back(std::move(v));
	}
	std::sort(voices.begin(), voices.end(), [](const VoiceProfile& a, const VoiceProfile& b) {
		if (a.character != b.character) return a.character < b.character;
		return a.name < b.name;
	});
}

const VoiceProfile* VoiceLibrary::find(const std::string& dir) const {
	for (const auto& v : voices)
		if (v.dir == dir) return &v;
	return nullptr;
}

int VoiceLibrary::usable_count() const {
	int n = 0;
	for (const auto& v : voices)
		if (v.usable()) ++n;
	return n;
}

} // namespace voc
