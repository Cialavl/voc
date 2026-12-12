export module tvlib.profile;
import std;

export extern "C++" {

// profile.pt：音色包里的参考音载体，引擎侧只用两个属性：
//   prompt_wav : float32 [1, 1, N]（补到整帧后另补 offset 帧）
//   prompt_dur : int64  [1]        （参考音帧数 = ceil(有效采样数 / hop)）
//
// 优先写成 TorchScript 模块（与历史音色包同格式）；若 libtorch 无法在进程内
// 构造脚本模块，则退回普通张量序列化（引擎两种都能读）。

namespace tvlib::profile {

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

} // namespace tvlib::profile

}
