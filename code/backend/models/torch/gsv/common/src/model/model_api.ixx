export module gsv.model;
import std;

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/model/fp16_auto.hpp
//
// fp16 自动决策（对齐官方 config.py:162-209::get_device_dtype_sm 的显存/算力规则）：
//   mem_gb = total_memory_GiB + 0.4
//   sm     = major + minor/10
//   * 无 CUDA / sm<5.3 / mem_gb<4          → CPU + fp32（官方直接回退 CPU；本引擎设备选择保持
//                                            调用方显式 use_cuda，只把 dtype 退回 fp32）
//   * sm==6.1 或 GTX16 系（sm7.5）           → CUDA + fp32（官方：fp16 在这两类卡上反而慢）
//   * sm>6.1 且 mem_gb>=4                   → CUDA + fp16
// 该头文件不依赖 torch，便于 CPU-only 构建也链接。
// ============================================================================

namespace gsv::model {

struct Fp16AutoDecision {
    bool fp16 = false;
    std::string reason;      // 中文决策依据（写日志/报告）
    bool cuda_available = false;
    int index = 0;
    int sm_major = 0;
    int sm_minor = 0;
    double total_memory_gb = 0.0;  // 未加 0.4 的物理显存 GiB
};

// use_cuda=false 时恒 fp16=false（官方 CPU 强制 is_half=false）。
Fp16AutoDecision resolve_fp16_auto(bool use_cuda, int device_index);
struct CudaDeviceInfo {
    int index, major, minor;
    std::uint64_t memory_bytes;
    std::string name;
};
Fp16AutoDecision select_inference_device(std::span<const CudaDeviceInfo> devices);
struct InferenceDevice {
    bool cuda = false;
    int index = 0;
    std::optional<bool> automatic_half;
};
InferenceDevice parse_inference_device(std::string_view text);

}  // namespace gsv::model

// ============================================================================
// gsv_cpp —— src/model/model_set.hpp
//
// v5 权重目录下 8 个 TorchScript 模块的定位 + CFM 变体清单（本头文件不依赖 torch）。
//
// CFM 的 sample_steps / cfg_rate 是「导出期常量」（图里按步数展开、cfg>0 时每步多一次
// 无条件估计器前向，见 tools/py/export_v5.py 的 ExportCFMV5），运行时只能在「目录里已导出、
// 且 meta.json 记录过」的变体之间选择。meta.json 的 cfm / cfm_variants 字段是唯一来源，
// 变体文件是否存在在 resolve() 里逐个校验。
//
// 兼容性：没有 meta.json（或没有 cfm_variants）的旧模型目录仍可正常使用，
// 只是运行时 steps/cfg 请求会回退默认 cfm.pt（由 v5_session 记 warn）。
// ============================================================================

namespace gsv::model {

inline constexpr double kCfmCfgTolerance = 1e-6;  // GUI 配置以 float 存储。

inline constexpr std::string_view kSslFile = "ssl.pt";
inline constexpr std::string_view kBertFile = "bert.pt";
// 可选 device-safe 变体（export_v5.py --device-safe/--half-safe）：device/dtype 动态图，可搬 CUDA
inline constexpr std::string_view kBertGpuFile = "bert_gpu.pt";
inline constexpr std::string_view kVqFile = "vq.pt";
inline constexpr std::string_view kRefPrepFile = "refprep.pt";
inline constexpr std::string_view kRefPrepGpuFile = "refprep_gpu.pt";
inline constexpr std::string_view kEncpFile = "encp.pt";
// speed 支持用的三段拆分（可选：存在则走 split 路径；见 tools/py/export_encp_split.py）
inline constexpr std::string_view kEncpS1File = "encp_s1.pt";          // codes,phones,ge -> y[1,192,T]
inline constexpr std::string_view kEncpBridgeFile = "encp_bridge.pt";  // y -> fea50（1x1 Conv + LeakyReLU）
inline constexpr std::string_view kEncpS2File = "encp_s2.pt";          // fea50,mask,ge -> fea
inline constexpr std::string_view kT2sFile = "t2s.pt";
inline constexpr std::string_view kCfmFile = "cfm.pt";
inline constexpr std::string_view kVocoderFile = "vocoder.pt";
inline constexpr std::string_view kCfmCudaFile = "cfm_cuda.pt";  // 可选：GPU 版默认图（CUDA trace）
inline constexpr std::string_view kMetaFile = "meta.json";       // 导出元数据（cfm 变体清单来源）

// CFM 采样变体（meta.json 的 cfm_variants 条目，对应一个 cfm_s{steps}_c{cfg}.pt）
struct CfmVariant {
    std::string file;           // 目录内文件名（cfm.pt 或 cfm_s{steps}_c{cfg}.pt）
    std::filesystem::path path; // dir / file
    std::int64_t steps = 0;
    double cfg_rate = 0.0;
    bool is_default = false;
};

struct ModelFiles {
    std::filesystem::path dir;
    std::string version;
    std::filesystem::path ssl;
    std::filesystem::path bert;
    std::filesystem::path bert_gpu;      // 可选 device-safe 变体（CUDA 会话优先）
    std::filesystem::path vq;
    std::filesystem::path refprep;
    std::filesystem::path refprep_gpu;   // 可选 device-safe 变体（CUDA 会话优先）
    std::filesystem::path encp;
    std::filesystem::path encp_s1;      // 可选
    std::filesystem::path encp_bridge;  // 可选
    std::filesystem::path encp_s2;      // 可选
    std::filesystem::path t2s;
    std::filesystem::path cfm;       // 默认 CFM 图（cfm.pt，必需）
    std::filesystem::path cfm_cuda;  // 可选：GPU 默认图（cfm_cuda.pt）
    std::filesystem::path vocoder;

    // ---------------- CFM 变体（meta.json） ----------------
    // 含默认条目（file 通常是 cfm.pt）；为空表示该目录不支持运行时 steps/cfg 切换。
    std::vector<CfmVariant> cfm_variants;
    // 默认变体的 steps/cfg 是否已知（meta.json 里有 cfm 字段或带 default 标记的变体）
    bool cfm_default_known = false;
    std::int64_t cfm_default_steps = 0;
    double cfm_default_cfg_rate = 0.0;
    double cfm_temperature = 0.875;

    // 校验目录下 8 个模块齐全；缺失时抛 std::runtime_error（列出缺失文件）
    static ModelFiles resolve(const std::filesystem::path& dir);

    // split 三段齐全时才启用（speed 支持）
    [[nodiscard]] bool has_encp_split() const { return !encp_s1.empty() && !encp_bridge.empty() && !encp_s2.empty(); }
    [[nodiscard]] std::filesystem::path probe_dir() const { return dir / "probe"; }
    [[nodiscard]] bool has_cfm_variants() const { return !cfm_variants.empty(); }

    // 按 (steps, cfg_rate) 查找变体；cfg_rate 用 1e-9 容差比较；找不到返回 nullptr。
    [[nodiscard]] const CfmVariant* find_cfm_variant(std::int64_t steps, double cfg_rate) const;

    // 模块文件大小（字节），日志展示用
    [[nodiscard]] static std::uintmax_t file_size(const std::filesystem::path& path);
};

}  // namespace gsv::model

// ============================================================================
// gsv_cpp —— src/model/torch_diag.hpp
//
// M0 遗留的 torch 级自检命令（从 main.cpp 挪进来，保证 main.cpp 不直接依赖 torch）：
//   run_selftest()  —— 静态 LibTorch 链接 / CPU 算子 / 后端探测
//   run_jit_probe() —— 加载一个 TorchScript 模块并做一次前向（验证导出/加载版本兼容）
// ============================================================================

namespace gsv::model {

// 退出码：0 通过 / 1 失败
int run_selftest();
int run_jit_probe(const std::filesystem::path& module_path);

}  // namespace gsv::model

}
