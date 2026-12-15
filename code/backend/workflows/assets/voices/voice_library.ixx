export module voc.workflows.assets.voices.voice_library;
import std;

export extern "C++" {

// 音色库：扫描 voices 下的音色包（profile.pt / source.wav / source.txt / from.txt）。

namespace voc {

struct VoiceLibrary;

struct VoiceProfile {
	std::string dir;         // 绝对路径
	std::string name;        // 目录名（角色_情绪_场景）
	std::string character;   // 第一个下划线前：角色
	std::string scene;       // 其余部分：情绪 / 场景
	std::string source_text; // 参考台词
	std::string from_text;   // 来源记录
	float seconds = 0.0f;    // 参考音时长
	bool has_profile = false;
	bool has_audio = false;        // source.wav：试听参考音频（不是合成/加载的前提）
	bool has_source_text = false;  // source.txt：参考台词（模型加载必需，且不能为空）
	bool profile_readable = false; // profile.pt 是普通文件、非空且可打开

	// 可加载并合成：模型实际需要 profile.pt（可读）+ 非空 source.txt；
	// 参考波形在 profile.pt 内，source.wav 只服务试听（审查 R12）。
	bool can_synthesize() const;
	bool can_preview() const;
	// 不能合成/试听时的具体原因（可操作时为空串），供错误提示直接展示。
	const std::string& synthesize_hint() const;
	const std::string& preview_hint() const;
	// 兼容旧名：语义等同 can_synthesize()。旧实现错误地要求 source.wav，已按审查 R12 修正。
	bool usable() const;

private:
	friend struct VoiceLibrary;
	bool can_synthesize_ = false;
	bool can_preview_ = false;
	std::string synthesize_hint_;
	std::string preview_hint_;
};

struct VoiceLibrary {
	std::vector<VoiceProfile> voices;
	std::string error;

	void scan(const std::string& voices_dir);
	const VoiceProfile* find(const std::string& dir) const;
	int usable_count() const;   // 可合成（can_synthesize）的音色数
};

} // namespace voc

}
