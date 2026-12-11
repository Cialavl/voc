module;
#include <torch/types.h>

export module gsv.model.api;
import std;
export import gsv.model;
export import gsv.acoustic.checkpoint;
export import gsv.t2s.checkpoint;

extern "C++" { namespace torch::jit { struct Module; } }

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/model/compare.hpp
//
// 张量对拍：浮点看最大绝对误差，整数（int64/int32/bool）看逐元素是否完全一致。
// t2s 采样不一致时用 int_mismatch_report 打印长度与前 N 个 token 差异。
// ============================================================================

namespace gsv::model {

struct TensorDiff {
    std::string actual_shape;
    std::string expected_shape;
    std::string actual_dtype;
    std::string expected_dtype;
    bool shape_matches = false;
    bool integer = false;             // 整数张量：要求逐元素完全一致
    double max_abs_diff = 0.0;        // 浮点：最大绝对误差；整数：最大差的绝对值（仅用于展示）
    double mean_abs_diff = 0.0;       // 浮点：平均绝对误差（判断是系统性偏差还是个别点）
    double rms_diff = 0.0;            // 浮点：误差的 RMS
    double signal_rms = 0.0;          // 浮点：参考信号的 RMS
    double snr_db = 0.0;              // 浮点：20*log10(signal_rms / rms_diff)
    bool has_snr = false;             // 参考信号为 0 或无误差时不报 SNR
    std::int64_t mismatch_count = 0;  // 整数：不一致元素个数

    [[nodiscard]] bool ok(double tolerance) const { return ok(tolerance, -1.0); }

    // 双条件判定：max 阈值 + 可选的平均误差阈值（mean_tolerance < 0 表示不检查均值）。
    // 跨实现（不同 BLAS/FFT）对拍时用它：允许尖峰，但不允许整体偏移。
    [[nodiscard]] bool ok(double max_tolerance, double mean_tolerance) const {
        if (!shape_matches) {
            return false;
        }
        if (integer) {
            return mismatch_count == 0;
        }
        if (max_abs_diff > max_tolerance) {
            return false;
        }
        return mean_tolerance < 0.0 || mean_abs_diff <= mean_tolerance;
    }

    // 一行摘要："max_err=1.234e-07 shape=[1,768,382] dtype=float32"
    [[nodiscard]] std::string summary() const;
};

TensorDiff compare_tensors(const torch::Tensor& actual, const torch::Tensor& expected);

std::string shape_string(const torch::Tensor& tensor);
std::string dtype_string(const torch::Tensor& tensor);

// 整数张量差异摘要（t2s 采样对不上时用）：长度 + 前 limit 个不一致位置
std::string int_mismatch_report(const torch::Tensor& actual, const torch::Tensor& expected, std::size_t limit = 20);

}  // namespace gsv::model

// ============================================================================
// gsv_cpp —— src/model/script_module.hpp
//
// TorchScript 模块加载 + 前向封装（torch 只出现在 model / pipeline 层）。
// 加载路径支持中文：优先用窄路径 API（libtorch 内部 std::ifstream(std::string)，MSVC 按 ANSI
// 解释），失败时回退到标准 std::ifstream(fs::path) + torch::jit::load(std::istream&)。
// ============================================================================

namespace gsv::model {

class ScriptModule {
public:
    ScriptModule();

    static ScriptModule load(const std::filesystem::path& path);

    [[nodiscard]] bool loaded() const { return loaded_; }
    torch::jit::Module& module() { return *module_; }

    // 设备/精度迁移（加载后调用；未加载时抛 std::runtime_error，避免对空 Module 调 to()）
    void to_device(const torch::Device& device);
    // 转半精度（torch::kHalf）。仅 CUDA 上使用；CPU 上 conv 等算子不支持 half，
    // 由调用方（V5Session）按模块白名单决定是否调用。
    ScriptModule& to_half();
    // 转任意浮点 dtype（用于 half 尝试失败后回退 fp32）
    ScriptModule& to_dtype(torch::ScalarType dtype);
    // 参数 dtype（当前全部参数应同 dtype；无参数时返回 kFloat32）。日志/探针用。
    [[nodiscard]] torch::ScalarType dtype() const;
    // 参数/浮点 buffer 所在 device（无参数时 CPU）。文本特征构建按它搬输入。
    [[nodiscard]] torch::Device device() const;

    // 单输出前向（TorchScript 的 forward(*args)）
    torch::Tensor forward(const std::vector<torch::Tensor>& args);

    // 多输出前向（Python 侧 forward 返回 tuple，如 refprep: (ge, mel2)）
    std::vector<torch::Tensor> forward_multi(const std::vector<torch::Tensor>& args);

    // 混合标量入参的前向（如 t2s 的 top_k:int / top_p:float / temperature:float / repetition_penalty:float）
    torch::Tensor forward_ivalues(const std::vector<c10::IValue>& args);

private:
    std::shared_ptr<torch::jit::Module> module_;
    bool loaded_ = false;
};

}  // namespace gsv::model

namespace gsv::model {
class EncoderWeights {
public:
    explicit EncoderWeights(const std::filesystem::path& source);
    void apply(ScriptModule& graph, std::string_view prefix) const;
private:
    std::unordered_map<std::string, torch::Tensor> tensors_;
};


}

// ============================================================================
// gsv_cpp —— src/model/pt_archive.hpp
//
// 读取 Python 侧 torch.save(dict) 落盘的「张量字典」.pt（probe/*.pt、bundle_ref.pt）。
//
// 重要（实测结论，与直觉不同）：
//   * torch::serialize::InputArchive::load_from(path) 内部就是 torch::jit::load(path)，
//     它只认「TorchScript 模块归档」（要求 zip 内有 model.json / constants.pkl），
//     读 torch.save(dict) 会报 "PytorchStreamReader failed locating file constants.pkl"。
//   * 正确入口是 torch::jit::pickle_load(bytes)：它内部用 PyTorchStreamReader 读
//     zip 里的 data.pkl + data/N（张量存储），格式与 Python torch.save 完全一致，
//     反序列化出来的顶层对象是 GenericDict，键为字符串、值为 Tensor / int。
//
// 因此这里：整文件读入内存 -> torch::jit::pickle_load -> 按 key 取 IValue。
// 只用在小文件（probe 1~3 MB、bundle 十几 MB），模型 .pt 仍走 jit::load。
// ============================================================================

namespace gsv::model {

class PtArchive {
public:
    // 打开并反序列化整个字典
    static PtArchive open(const std::filesystem::path& path);

    PtArchive() = default;

    [[nodiscard]] const std::vector<std::string>& keys() const { return keys_; }
    [[nodiscard]] bool has(std::string_view key) const;

    // 必存在：缺失时抛 std::runtime_error（信息里带 key 名与文件路径）
    torch::Tensor read_tensor(std::string_view key);
    std::optional<torch::Tensor> try_read_tensor(std::string_view key);

    // 整数：兼容「int64 标量张量」与「Python int」两种 pickle 形态
    std::int64_t read_int(std::string_view key);
    std::optional<std::int64_t> try_read_int(std::string_view key);

private:
    const c10::IValue* find_value(std::string_view key) const;

    // 注意：Dict<IValue,IValue> 不能用默认构造（会触发 static_assert），
    // 必须用 AnyType 显式构造出 GenericDict，与 Python dict 反序列化后的形态一致。
    c10::Dict<c10::IValue, c10::IValue> dict_{c10::AnyType::get(), c10::AnyType::get()};
    std::vector<std::string> keys_;
    std::filesystem::path path_;
};

}  // namespace gsv::model


}
