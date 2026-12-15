module gsv.training.job;
import std;

// 日志目录命名策略（纯值规则）：放在 voc_training_policy，业务编排与后端会话
// 都只依赖同一份策略，后端不引用业务归档中的符号。
extern "C++" {
namespace gsv::train {

std::filesystem::path training_log_directory(const std::filesystem::path& experiment, TrainingKind kind,
                                             TrainingVersion version, int rank) {
    const std::string stem = version == TrainingVersion::Dev ? "v5dev" : "v5turbo";
    if (kind == TrainingKind::S1) return experiment / ("logs_s1_" + stem);
    if (kind == TrainingKind::S2Lora) return experiment / ("logs_s2_" + stem + "_lora_" + std::to_string(rank));
    return experiment / ("logs_s2_" + stem);
}

} // namespace gsv::train
} // extern "C++"
