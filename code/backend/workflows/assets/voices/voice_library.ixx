export module voc.workflows.assets.voices.voice_library;
import std;

export extern "C++" {

// 音色库：扫描 audio_text/voices 下的音色包（profile.pt / source.wav / source.txt / from.txt）。

namespace voc {

struct VoiceProfile {
	std::string dir;         // 绝对路径
	std::string name;        // 目录名（角色_情绪_场景）
	std::string character;   // 第一个下划线前：角色
	std::string scene;       // 其余部分：情绪 / 场景
	std::string source_text; // 参考台词
	std::string from_text;   // 来源记录
	float seconds = 0.0f;    // 参考音时长
	bool has_profile = false;
	bool has_audio = false;

	bool usable() const { return has_profile && has_audio; }
};

struct VoiceLibrary {
	std::vector<VoiceProfile> voices;
	std::string error;

	void scan(const std::string& voices_dir);
	const VoiceProfile* find(const std::string& dir) const;
	int usable_count() const;
};

} // namespace voc

}
