export module voc.workflows.conversion.rvc_conversion_plan;
import std;
export import voc.inference.service.rvc;
export import voc.workflows.settings.config;

export namespace voc::workflows::conversion {

// RVC 离线转换的输入（由页面/外壳提供；纯规划函数不读 App 成员）。
struct RvcConversionInputs {
    std::string input;                      // 单文件或目录
    std::vector<std::string> selected_files; // 非空 = 已选文件列表，优先于 input 作为批量输入
    bool recursive = false;                 // 仅目录批量且未选文件列表时生效
    bool overwrite = true;                  // 批量覆盖已存在文件
    std::optional<std::int64_t> seed_override; // 非空时覆盖 cfg.rvc_seed（测试/环境钩子）
};

struct RvcConversionPlan {
    RvcOptions options;       // 实际交给 RvcRunner 的请求；单文件输出在 options.output_wav
    bool batch = false;
    bool selected_files = false;
    std::string input_label;  // 日志/状态用输入摘要（"N 个文件" 或原始 input）
};

// 0/1/2 = WAV 三种位深，3=FLAC，4=MP3，5=M4A；其它值按 WAV（与既有行为一致）。
std::string rvc_output_extension(int output_format);

// 把 AppConfig + 输入映射为 RvcOptions：
//   - selected_files 非空优先作为批量输入（忽略 input 目录判断，recursive 强制 false）；
//   - input 是目录且未选文件列表时走目录批量；
//   - 单文件输出 <rvc_dir>/<stem>_rvc<ext>，已存在则尝试 _rvc2.._rvc99（原有上限）；
//   - 设备/fp16/切段/输出格式/seed 全部来自 cfg，seed_override 可覆盖。
// 不修改 cfg、不创建目录；调用方负责 ensure_directory(rvc_dir)。
RvcConversionPlan plan_rvc_conversion(const AppConfig& cfg, const std::string& rvc_dir,
                                      const RvcConversionInputs& inputs);

} // namespace voc::workflows::conversion
