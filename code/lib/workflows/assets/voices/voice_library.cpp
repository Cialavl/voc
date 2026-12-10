#include "lib/workflows/assets/voices/voice_library.h"

#include "lib/audio/buffer/audio_clip.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <algorithm>

namespace voc {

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
		if (v.has_audio) v.seconds = wav_duration(audio);
		if (path_exists(source)) v.source_text = trim_copy(read_text_file(source));
		if (path_exists(from)) v.from_text = trim_copy(read_text_file(from));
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
