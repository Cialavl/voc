export module voc.audio.analysis.energy;
import std;

export extern "C++" {

// 能量谷分析：与 numpy 版逐位同构，但用 libtorch 张量实现（CPU / CUDA 同一份代码）。
//
//   win=25ms, hop=10ms 的加窗 RMS → 5 点滑动平均 → 局部极小（±2 帧）→ 0.3s 去重
//
// 不需要任何模型文件；若以后换成真正的 VAD 模型（如 Silero 的 TorchScript），
// 只需让它在同样的 10ms 时间轴上产出概率/能量，接口不变。

namespace voc::audio {

struct EnergyTrace {
    std::vector<float> frames;     // 每 hop 一帧的平滑 RMS
    std::vector<double> valleys;   // 候选切分点（秒）
    double mean_abs = 0.0;         // 全段平均绝对值（静音判定的基准）
    bool on_cuda = false;          // 实际使用的设备
};

struct EnergyParams {
    int sample_rate = 24000;
    bool prefer_cuda = false;
};

// diagnostics 非空时写入后端选择/回退原因（"cuda" / "cpu" / "cuda 失败: ..."）
EnergyTrace analyze_energy(const std::vector<float>& mono, const EnergyParams& params,
                           std::string* diagnostics = nullptr);

// [start, end) 区间的平均绝对值；越界自动裁剪
double mean_abs_between(const std::vector<float>& mono, double start, double end, int sample_rate);

} // namespace voc::audio

}
