module;
#include <torch/optim/optimizer.h>
#include <torch/types.h>

export module rvc.training.checkpoint;
import std;
import rvc.io;

export extern "C++" {

// RVC 官方训练检查点（G_<global_step>.pth / D_<global_step>.pth）读写。
//
// 官方格式（voc/Retrieval-based-Voice-Conversion-WebUI/train/utils.py::save_checkpoint）：
//   {
//     'model':         OrderedDict[str, Tensor]     # 训练态 state_dict（net_g 含 enc_q；net_d 为 MPD）
//     'iteration':     int                          # epoch（官方变量名 iteration/epoch_str）
//     'optimizer':     Python torch.optim.AdamW.state_dict():
//                        {'state': {int: {'step': float32 标量张量,
//                                         'exp_avg': Tensor, 'exp_avg_sq': Tensor}},
//                         'param_groups': [{'params': [int...], 'lr', 'betas', 'eps',
//                                            'weight_decay', 'amsgrad', 'maximize', 'foreach',
//                                            'capturable', 'differentiable', 'fused',
//                                            'decoupled_weight_decay'}]}
//     'learning_rate': float                        # 官方字段：基础学习率（hps.train.learning_rate）
//   }
// 本实现额外写 'cpp_meta'（Python torch.load 会忽略）：
//   {'format': 'rvc-cpp-train-ckpt', 'kind': 'G'/'D', 'global_step', 'epochs',
//    'save_every_epoch', 'if_latest'}
//
// 兼容性：
//   * 文件是 zip+pickle（torch.save 格式），Python torch.load 可直接读；
//   * optimizer 结构可被 Python torch.optim.AdamW.load_state_dict() 接受；
//   * state 的整数键是「参数全局序号」，顺序与 param_groups[].params 一致（本实现与官方一致，
//     单 param_group 时即 optimizer 构造时的参数顺序）。
//
// 本文件是 rvc_train 内部头（trainer.cpp 与 test_train_resume 用），不对外暴露。

namespace rvc::train {

/// 一个官方格式训练检查点（G 或 D）。
struct TrainCheckpoint {
    std::unordered_map<std::string, torch::Tensor> model;
    std::int64_t iteration = 0;       ///< 官方 'iteration'：保存时的 epoch（1 起）
    std::int64_t global_step = 0;     ///< C++ 扩展：保存时的 global_step（= epoch * steps_per_epoch）
    double learning_rate = 0.0;  ///< 官方 'learning_rate'：基础 lr（不是当前 scheduler lr）
    rvc::io::Value optimizer;    ///< 官方 'optimizer'：AdamW.state_dict() 结构
};

/// 保存元信息（文件名与 cpp_meta）。
struct TrainCheckpointMeta {
    std::string kind = "G";       ///< "G" / "D"
    std::int64_t global_step = 0;      ///< 文件名里的数字（normal 模式）
    std::int64_t epochs = 0;           ///< 本次训练的总 epoch 数
    std::int64_t save_every_epoch = 1;
    bool if_latest = false;
};

/// optimizer（要求 AdamW）→ 官方 Python optimizer.state_dict() 兼容 Value。
/// 参数上没有 state 的会被跳过（与 Python 一致：首步前/无梯度的参数没有 state）。
rvc::io::Value optimizer_state_value(torch::optim::Optimizer& optimizer);

/// 从官方 optimizer.state_dict() 结构恢复 optimizer（param_groups + 每参数 state）。
/// 校验：param_group 数一致、state 的整数键在 [0, 参数总数)、state 内张量可转成参数 dtype/device。
std::expected<void, std::string> restore_optimizer_state(torch::optim::Optimizer& optimizer,
                                                         const rvc::io::Value& value);

/// 写官方格式训练检查点（zip+pickle，Python torch.load 可读）。
std::expected<void, std::string> save_train_checkpoint(const std::filesystem::path& path,
                                                       const TrainCheckpoint& checkpoint,
                                                       const TrainCheckpointMeta& meta);

/// 读官方格式训练检查点（校验 model/iteration/optimizer/learning_rate 四键）。
std::expected<TrainCheckpoint, std::string> load_train_checkpoint(
    const std::filesystem::path& path);

std::expected<std::unordered_map<std::string, torch::Tensor>, std::string>
load_pretrained_training_model(const std::filesystem::path& path);

/// 官方文件名：<prefix>_<global_step>.pth；if_latest 时固定 <prefix>_2333333.pth。
std::filesystem::path train_checkpoint_path(const std::filesystem::path& dir,
                                            const std::string& prefix,
                                            std::int64_t global_step,
                                            bool if_latest);

/// 在 dir 里找 <prefix>_<数字>.pth 中数字最大者（文件名数字解析失败/无匹配 → nullopt）。
/// 目录不存在也返回 nullopt（不报错）；只有文件系统错误才返回 unexpected。
std::expected<std::optional<std::filesystem::path>, std::string> find_latest_train_checkpoint(
    const std::filesystem::path& dir, const std::string& prefix);

/// optimizer.state() 里的 state 条目数 / 最大 step（用于日志与测试验证恢复结果）。
std::int64_t optimizer_state_count(const torch::optim::Optimizer& optimizer);
std::int64_t optimizer_max_step(const torch::optim::Optimizer& optimizer);

}  // namespace rvc::train

}
