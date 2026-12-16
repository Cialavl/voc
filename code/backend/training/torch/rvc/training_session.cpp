module voc.training.conversion.rvc;
import std;
import voc.training.conversion.rvc.backend;

// ============================================================================
// RVC 训练业务门面（切片 C）。
//
// 本单元不再包含解码/数据集/特征/trainer/索引等执行编排，也不链接 Torch/RVC
// 计算实现：只通过训练层端口 voc.training.conversion.rvc.backend 分派到组合根
// 安装的 RvcTrainingBackend（Torch 后端 RvcTrainingSession）。无后端误链接时返回
// 含组合根修复指引的失败结果；后端异常沿用旧入口的“训练异常：”失败结果契约。
// 纯路径规则 rvc_prepared_manifest/rvc_speaker_source_path 在端口模块 backend.cpp。
// ============================================================================

extern "C++" {
namespace voc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

RvcTrainOutcome failed_outcome(RvcTrainStage stage, std::string error, Clock::time_point started) {
    RvcTrainOutcome outcome;
    outcome.stage = stage;
    outcome.ok = false;
    outcome.error = std::move(error);
    outcome.seconds = seconds_since(started);
    return outcome;
}

} // namespace

RvcTrainOutcome run_rvc_training(const RvcTrainOptions& options, std::stop_token token, const RvcTrainingEvents& events) {
    const auto started = Clock::now();
    if (token.stop_requested()) {
        auto stopped = failed_outcome(options.stage, "已取消", started);
        stopped.cancelled = stopped.cancel_requested = true;
        stopped.terminal = classify_rvc_train_terminal(false, true, false, true);
        return stopped;
    }
    try {
        auto backend = require_rvc_training_backend();
        return backend->run_training(options, token, events);
    } catch (const std::exception& error) {
        return failed_outcome(options.stage, std::string("训练异常：") + error.what(), started);
    } catch (...) {
        return failed_outcome(options.stage, "训练异常：未知错误", started);
    }
}

} // namespace voc
} // extern "C++"
