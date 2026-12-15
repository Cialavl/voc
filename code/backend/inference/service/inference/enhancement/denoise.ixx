export module voc.inference.service.enhancement.denoise;
import std;
export import voc.audio.batch;

export extern "C++" {
namespace voc::inference {

using gsv::train::AudioBatchResult;
using gsv::train::DenoiseOptions;

// R10：增强（UVR 人声分离 / FRCRN 降噪）的设备策略。
//
// 背景：切片工作台的「自动」曾把字面值 "auto" 直接交给只接受 cpu/cuda/dml 的模型，
// 第一次调用必然在参数校验阶段失败，却被界面归因成「GPU 不可用」。这里把
// 「模型种类 → 允许的具体设备 → 自动模式的尝试顺序」抽成纯规则（不依赖 Torch /
// 模型 / GPU），由服务在调用模型前解析，任何模型都收不到 "auto"。
enum class EnhancementModelFamily {
    UvrVr,        // UVR VR/HP2 等 .pth 分离网络（Torch，CPU/CUDA）
    UvrFoxJoy,    // UVR FoxJoy .onnx（ONNX Runtime，CPU/CUDA/DirectML）
    UvrRoformer,  // UVR Roformer .ckpt（Torch，CPU/CUDA）
    Frcrn,        // FRCRN 降噪（Torch，CPU/CUDA；不支持 DirectML）
};

// 按权重扩展名判定模型族：.onnx = FoxJoy，.ckpt = Roformer，其余（.pth = 默认）
// 视为 VR/HP2。降噪路径恒为 FRCRN（uvr=false）。
inline EnhancementModelFamily enhancement_model_family(const std::filesystem::path& weights, bool uvr) {
    if (!uvr) return EnhancementModelFamily::Frcrn;
    std::wstring extension = weights.extension().wstring();
    for (auto& ch : extension)
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
    if (extension == L".onnx") return EnhancementModelFamily::UvrFoxJoy;
    if (extension == L".ckpt") return EnhancementModelFamily::UvrRoformer;
    return EnhancementModelFamily::UvrVr;
}

struct EnhancementDevicePlan {
    // 依次尝试的具体设备（cpu/cuda/dml）。显式请求只含一项；自动模式按模型能力排序。
    std::vector<std::string> candidates;
    bool automatic = false;
    // 非空 = 设备参数本身不受支持（参数错误），调用方不得尝试、不得回退。
    std::string error;
    // 面向日志的解析说明（自动模式为何按这个顺序）。
    std::string note;
};

// 纯设备解析规则：
//   - 显式 cpu/cuda 直接透传；FoxJoy 额外接受 dml（directml 别名归一为 dml）；
//   - "auto"（兼容旧调用方的空串）按模型族展开：VR/Roformer/FRCRN 先 CUDA 后 CPU，
//     FoxJoy 先 DirectML 后 CPU；自动模式才允许在运行时回退；
//   - 其余（包括把 "auto" 之外的自由文本、FRCRN 的 dml、VR 的 dml）作为参数错误返回。
inline EnhancementDevicePlan plan_enhancement_devices(EnhancementModelFamily family,
                                                      std::string_view requested) {
    EnhancementDevicePlan plan;
    std::string device(requested);
    for (auto& ch : device)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    if (device == "directml") device = "dml";
    const bool foxjoy = family == EnhancementModelFamily::UvrFoxJoy;
    const bool denoise = family == EnhancementModelFamily::Frcrn;
    if (device.empty() || device == "auto") {
        plan.automatic = true;
        if (!denoise) plan.candidates.push_back(foxjoy ? "dml" : "cuda");
        else plan.candidates.push_back("cuda");
        plan.candidates.push_back("cpu");
        plan.note = denoise ? "自动：优先 CUDA，不可用时回退 CPU"
                   : foxjoy ? "自动：优先 DirectML，不可用时回退 CPU"
                            : "自动：优先 CUDA，不可用时回退 CPU";
        return plan;
    }
    const bool known = device == "cpu" || device == "cuda" || (foxjoy && device == "dml");
    if (!known) {
        if (device == "dml") {
            plan.error = denoise ? "FRCRN 降噪不支持 DirectML，可用设备为 cpu 或 cuda"
                                 : "该 UVR 权重（VR/HP2 或 Roformer）不支持 DirectML，可用设备为 cpu 或 cuda；"
                                   "只有 FoxJoy ONNX 权重支持 dml";
        } else {
            plan.error = denoise ? "FRCRN 降噪设备必须是 cpu、cuda 或 auto"
                                 : "UVR 设备必须是 cpu、cuda" + std::string(foxjoy ? "、dml 或 auto" : " 或 auto");
        }
        return plan;
    }
    plan.candidates.push_back(device);
    plan.note = "显式设备：" + device;
    return plan;
}

// 服务回传的实际执行信息，供工作流记录真实设备与回退原因（不再靠猜日志前缀）。
struct EnhancementExecution {
    std::string requested;            // 原始设备请求（cpu/cuda/dml/auto）
    std::string device;               // 实际执行的设备
    bool automatic = false;
    bool fallback = false;
    std::string fallback_reason;      // 自动模式为何退到后续设备（含上一设备的真实错误）
};

// 按计划逐个设备执行；返回第一个可用结果。
//   - 显式设备（automatic=false）失败直接抛出，绝不回退；
//   - 自动模式只在「运行时失败」或「整批没有产出」时换下一个设备；
//   - 参数错误（std::invalid_argument，例如权重/目录/格式不合法）不重试、不掩盖；
//   - 取消立即返回；部分成功（已有产物）不换设备重跑，避免重复写出同一批文件。
template <class Run>
AudioBatchResult run_enhancement_with_devices(const EnhancementDevicePlan& plan,
                                              EnhancementExecution* execution, Run&& run) {
    if (!plan.error.empty()) throw std::invalid_argument(plan.error);
    if (plan.candidates.empty()) throw std::invalid_argument("增强设备解析结果为空");
    if (execution) {
        *execution = {};
        execution->requested = plan.automatic ? "auto" : plan.candidates.front();
        execution->automatic = plan.automatic;
    }
    for (std::size_t index = 0; index < plan.candidates.size(); ++index) {
        const std::string& device = plan.candidates[index];
        const bool last = index + 1 >= plan.candidates.size();
        AudioBatchResult result;
        std::string failure;
        try {
            result = run(device);
        } catch (const std::invalid_argument&) {
            throw;   // 参数/权重错误：不是设备问题，不能借自动模式掩盖
        } catch (const std::exception& error) {
            if (!plan.automatic || last) throw;
            failure = std::format("{} 不可用：{}", device, error.what());
        }
        if (failure.empty()) {
            if (execution) execution->device = device;
            if (!plan.automatic || result.cancelled) return result;
            if (result.failed == 0) return result;       // 成功（或没有可处理文件）
            if (result.outputs > 0 || last) return result;   // 部分成功不重跑；最后一次返回现状
            failure = std::format("{} 未产生任何输出（失败 {} 个文件）", device, result.failed);
        }
        if (execution) {
            execution->fallback = true;
            execution->fallback_reason = failure;
        }
    }
    return {};
}

// 批量降噪。request.device 可为 cpu/cuda/auto；auto 由本服务按模型能力解析为具体设备，
// 不再把 "auto" 传给模型。execution 非空时回传实际设备与回退原因。
AudioBatchResult denoise(const DenoiseOptions& request, std::stop_token stop,
                         const std::function<void(const gsv::train::AudioBatchProgress&)>& progress,
                         EnhancementExecution* execution = nullptr);

} // namespace voc::inference
}
