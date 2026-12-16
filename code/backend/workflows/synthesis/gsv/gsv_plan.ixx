export module voc.workflows.synthesis.gsv.plan;
import std;
export import voc.compute.gsv.synthesis;
export import voc.workflows.settings.config;

export namespace voc::workflows::gsv_plan {

// GSV 权重源：直接取自 AppConfig 的三个持久化路径。
compute::gsv::WeightSources configured_weights(const AppConfig& cfg);

enum class WeightValidationKind { Ok, MissingSovits, MissingFile };

struct WeightValidation {
    WeightValidationKind kind = WeightValidationKind::Ok;
    std::string path;   // MissingFile 时为第一个不存在的权重路径
};

// 按既有顺序 gpt -> sovits -> sovits_base 检查：
//   - sovits_base 非空但 sovits 为空：MissingSovits（不发文件系统探测）；
//   - 跳过空路径；第一个非普通文件的路径返回 MissingFile。
// 返回结构化结果而不在这里拼 UI 文案（本地化由 调用方负责）。
WeightValidation validate_weights(const compute::gsv::WeightSources& weights);

// 持久化三态字符串（auto/on/off）-> 纯请求 Fp16Mode；其它值按 Auto。
compute::gsv::Fp16Mode fp16_mode_from_config(std::string_view value) noexcept;

// 旧版 GPU 模块不支持的选项名（顿号分隔，按既有顺序），空 = 全部可传。
std::string gpu_ignored_params(const AppConfig& cfg);

// 输出文件名/完整请求由调用方传入时间戳，保证计划可确定性测试。
std::string output_name(std::int64_t unix_seconds);
compute::gsv::Request make_request(const AppConfig& cfg, std::int64_t unix_seconds);

// 合成输入就绪校验（不含 models.gsv_ready；由 GsvSynthesis::gsv_can_run 组合）。
bool inputs_ready(const AppConfig& cfg);

} // namespace voc::workflows::gsv_plan
