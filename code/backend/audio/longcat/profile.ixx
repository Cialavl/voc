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

// 扫描时只读取 Torch ZIP 的目录，不执行反序列化。张量类型、形状和帧数在加载时校验。
// 两种写法都包含 data.pkl、参考波形和帧数两个存储块。小型音色包不需要 ZIP64 目录偏移。
inline bool has_profile_archive(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (size < 22) return false;
    const auto read = [&](std::streamoff offset, std::size_t count) {
        std::string bytes(count, '\0');
        input.seekg(offset);
        if (!input.read(bytes.data(), static_cast<std::streamsize>(count))) bytes.clear();
        return bytes;
    };
    const auto number = [](const std::string& data, std::size_t at, std::size_t width) {
        std::uint32_t n = 0;
        for (std::size_t j = 0; j < width; ++j)
            n |= std::uint32_t(static_cast<unsigned char>(data[at + j])) << (8 * j);
        return n;
    };
    if (read(0, 4) != "PK\x03\x04") return false;
    const auto end = read(size - 22, 22);
    if (!end.starts_with("PK\x05\x06")) return false;
    const auto length = number(end, 12, 4);
    const auto offset = number(end, 16, 4);
    if (length > 65536 || std::uint64_t(offset) + length > std::uint64_t(size - 22)) return false;
    const auto directory = read(offset, length);
    std::map<std::string, std::uint32_t> records;
    for (std::size_t pos = 0; pos < directory.size();) {
        if (directory.size() - pos < 46 || directory.compare(pos, 4, "PK\x01\x02") != 0) return false;
        const auto name_size = number(directory, pos + 28, 2);
        const auto next = pos + 46 + name_size + number(directory, pos + 30, 2) + number(directory, pos + 32, 2);
        if (next > directory.size() || number(directory, pos + 42, 4) >= offset) return false;
        records.emplace(directory.substr(pos + 46, name_size), number(directory, pos + 24, 4));
        pos = next;
    }
    for (const auto& [name, bytes] : records) {
        if (!name.ends_with("/data.pkl") || !bytes) continue;
        const auto root = name.substr(0, name.size() - 8);
        const auto wav = records.find(root + "data/0");
        const auto dur = records.find(root + "data/1");
        if (wav != records.end() && wav->second && wav->second % 4 == 0 &&
            dur != records.end() && dur->second == 8) return true;
    }
    return false;
}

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
    bool profile_readable = false;    // profile.pt 通过归档结构预检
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
        else if (!facts.profile_readable) result.synthesize_hint = "profile.pt 不可读或音色包格式无效";
        else if (!facts.has_source_text) result.synthesize_hint = "缺少 source.txt（参考台词）";
        else result.synthesize_hint = "source.txt 为空（参考台词不能为空）";
    }
    result.can_preview = facts.has_preview_audio;
    if (!result.can_preview) result.preview_hint = "缺少 source.wav（试听参考音频）";
    return result;
}

} // namespace voc::longcat::profile

}
