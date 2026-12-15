export module voc.training.conversion.rvc;
import std;
export import voc.training.conversion.rvc.backend;

// ============================================================================
// RVC 训练业务门面（项目公共 API）。
//
// 值类型（RvcTrainOptions/RvcTrainOutcome/RvcTrainingEvents/RvcTrainDiagnostics）、
// 端口 RvcTrainingBackend 与纯路径规则由训练层模块
// voc.training.conversion.rvc.backend 定义并在此重导出；本模块只保留业务入口
// 声明与实现所属的薄门面。run_rvc_training 的实现位于 training_session.cpp：
// 查找组合根安装的 Torch 后端并委托执行，未安装/后端异常按既有 API 契约转为
// RvcTrainOutcome 失败诊断返回（不抛异常）。rvc_train_stage_name 仍由训练服务
// （inference/service/training/rvc_train_runner.cpp）定义。
// ============================================================================

export extern "C++" {

namespace voc {

const char* rvc_train_stage_name(RvcTrainStage stage);

RvcTrainOutcome run_rvc_training(const RvcTrainOptions& options, std::stop_token stop, const RvcTrainingEvents& events);

} // namespace voc

}
