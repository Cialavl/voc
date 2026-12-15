export module voc.longcat.profile;
import std;

export extern "C++" {

// profile.pt：音色包里的参考音载体，引擎侧只用两个属性：
//   prompt_wav : float32 [1, 1, N]（补到整帧后另补 offset 帧）
//   prompt_dur : int64  [1]        （参考音帧数 = ceil(有效采样数 / hop)）
//
// 优先写成 TorchScript 模块（与历史音色包同格式）；若 libtorch 无法在进程内
// 构造脚本模块，则退回普通张量序列化（引擎两种都能读）。
//
// 本模块是纯项目格式契约（无 Torch/SDK 依赖），工作流与模型实现共享；
// Torch 序列化实现位于模型层目标 voc_longcat_profile（profile.cpp 作为本模块的实现单元）。

namespace voc::longcat::profile {

enum class ProfileFormat { ScriptModule, TensorPair };

struct ProfileInfo {
    std::int64_t frames = 0;
    std::size_t padding_samples = 0;  // 末帧内补零，不含编码器 offset
    ProfileFormat format = ProfileFormat::ScriptModule;
    std::string detail;   // 退回张量向量时的原因
};

ProfileInfo write_profile(const std::vector<float>& chunk, int hop, int offset, const std::string& utf8_path);

// 读回校验：属性形状 / 帧数是否符合预期
bool verify_profile(const std::string& utf8_path, std::int64_t expected_frames, std::string& error);

// —— 音色包资产判定（纯契约）——
// 目的（审查 R12）：工作台、CLI 与模型入口共用同一份“可合成/可试听”条件，避免资产判定
// 与实际加载条件漂移。与模型加载条件对齐：
//   * 合成/加载需要 profile.pt（可读）+ 非空 source.txt（参考台词）；参考波形在 profile.pt 内；
//   * source.wav 只用于界面试听，不是加载/合成前提。
// 本模块只做纯规则；文件事实（存在、可读、文本内容）由工作流音色库或模型服务采集后传入。
struct VoiceAssetFacts {
    bool has_profile = false;          // profile.pt 存在
    bool profile_readable = false;    // profile.pt 是普通文件、非空、可打开
    bool has_source_text = false;     // source.txt 存在
    bool source_text_empty = true;    // source.txt 去首尾空白后为空（读不到也按空处理）
    bool has_preview_audio = false;   // source.wav 存在（试听参考音频）
};

struct VoiceAssetAssessment {
    bool can_synthesize = false;  // 可加载并合成
    bool can_preview = false;     // 可试听（只需要参考 wav）
    std::string synthesize_hint;  // 不能合成时的具体原因（可合成时为空）
    std::string preview_hint;     // 不能试听时的具体原因
};

inline VoiceAssetAssessment assess_voice_assets(const VoiceAssetFacts& facts) {
    VoiceAssetAssessment result;
    result.can_synthesize =
        facts.has_profile && facts.profile_readable && facts.has_source_text && !facts.source_text_empty;
    if (!result.can_synthesize) {
        if (!facts.has_profile) result.synthesize_hint = "缺少 profile.pt（参考音编码文件）";
        else if (!facts.profile_readable) result.synthesize_hint = "profile.pt 不可读或为空";
        else if (!facts.has_source_text) result.synthesize_hint = "缺少 source.txt（参考台词）";
        else result.synthesize_hint = "source.txt 为空（参考台词不能为空）";
    }
    result.can_preview = facts.has_preview_audio;
    if (!result.can_preview) result.preview_hint = "缺少 source.wav（试听参考音频）";
    return result;
}

} // namespace voc::longcat::profile

}
