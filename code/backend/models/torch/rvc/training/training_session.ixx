export module rvc.training.torch_session;
import std;
import voc.training.conversion.rvc.backend;

// ============================================================================
// 后端拥有的 Torch RVC 训练会话（切片 C，对齐 GSV TorchTrainingSession）。
//
// RvcTrainingSession 实现项目端口 voc.training.conversion.rvc.backend::RvcTrainingBackend，
// 拥有 RVC 训练请求的完整执行编排：阶段判定、输入校验、CUDA/AMP 审计、断点目录决策、
// 多说话人清单扫描、素材解码、数据集/特征构建（RvcSession::prepare）、trainer 微调
// （RvcSession::train + loss.csv/诊断/进度映射）、faiss IVF 索引构建（IndexGroup）以及
// 结果/审计日志/异常归类；数学、超参、RNG、路径与日志文案保持原实现不变。
// 训练业务 voc.training.conversion.rvc 只做门面分派。
// ============================================================================

export extern "C++" {
namespace voc {

class RvcTrainingSession final : public RvcTrainingBackend {
public:
    RvcTrainingSession();
    ~RvcTrainingSession() override;
    RvcTrainingSession(const RvcTrainingSession&) = delete;
    RvcTrainingSession& operator=(const RvcTrainingSession&) = delete;

    RvcTrainOutcome run_training(const RvcTrainOptions& options, std::stop_token stop,
                                 const RvcTrainingEvents& events) override;
};

// 组合根/测试可显式取得的 Torch RVC 训练后端实例。
std::shared_ptr<RvcTrainingBackend> make_torch_rvc_training_session();
// 幂等安装显式入口：已安装实现存在时不覆盖，返回后保证进程内已有后端。
void install_torch_rvc_training_session();

} // namespace voc
} // export extern "C++"
