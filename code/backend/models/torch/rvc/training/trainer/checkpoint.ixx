module;
#include <torch/optim/optimizer.h>
#include <torch/types.h>

export module rvc.training.checkpoint;
import std;
import rvc.io;
export import voc.compute.rvc;
// TrainAmpScalerState 的唯一来源是纯契约模块 rvc.training.amp_state（仅依赖 std），
// 这里重导出保持 rvc::train::TrainAmpScalerState 名称与既有调用方兼容。
export import rvc.training.amp_state;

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
//   可选 'save_id'（同次保存的 G/D 共用标识）与 'gan_enabled'（保存时是否启用 GAN）；
//   旧检查点没有这两个键。R06 的成对恢复规则（checkpoint_plan.*）以此判断 G/D 是否同一次保存。
//   可选 'amp_state'：{'scale': float, 'growth_tracker': int, 'growth_interval': int,
//                      'skipped_steps': int}
//   'amp_state' 是手写 AMP GradScaler 的可恢复状态：只在 AMP 实际启用的 G 检查点写出；
//   D 检查点不写（D/G 共用同一个 scaler，只随 G 状态持久化）；未启用 AMP 的检查点、旧检查点
//   没有该键，读取为 nullopt。字段均为 Python torch.load(weights_only=True) 可接受的内建标量。
//
// 兼容性：
//   * 文件是 zip+pickle（torch.save 格式），Python torch.load 可直接读；
//   * optimizer 结构可被 Python torch.optim.AdamW.load_state_dict() 接受；
//   * state 的整数键是「参数全局序号」，顺序与 param_groups[].params 一致（本实现与官方一致，
//     单 param_group 时即 optimizer 构造时的参数顺序）。
//
// 本文件是 rvc_train 内部头（trainer.cpp 与 test_train_resume 用），不对外暴露。

namespace rvc::train {

// TrainAmpScalerState（含 scale/growth_tracker/growth_interval/skipped_steps 默认值）、
// validate_amp_scaler_state、resolve_amp_scaler_restore、advance_amp_scaler_state 与
// cpp_meta.amp_state 纯字段映射由 rvc.training.amp_state 提供，本模块重导出。

/// 一个官方格式训练检查点（G 或 D）。
struct TrainCheckpoint {
    std::unordered_map<std::string, torch::Tensor> model;
    std::int64_t iteration = 0;       ///< 官方 'iteration'：保存时的 epoch（1 起）
    std::int64_t global_step = 0;     ///< C++ 扩展：保存时的 global_step（= epoch * steps_per_epoch）
    double learning_rate = 0.0;  ///< 官方 'learning_rate'：基础 lr（不是当前 scheduler lr）
    rvc::io::Value optimizer;    ///< 官方 'optimizer'：AdamW.state_dict() 结构
    /// C++ 扩展（可选）：G 检查点 cpp_meta.amp_state；AMP 关闭、D 检查点、旧检查点为 nullopt。
    std::optional<TrainAmpScalerState> amp_state;
    /// C++ 扩展（可选）：同次保存的 G/D 共用标识；旧检查点为空。
    std::string save_id;
    /// C++ 扩展（可选）：保存时训练是否启用 GAN；旧检查点/旧 D 检查点为 nullopt。
    std::optional<bool> gan_enabled;
};

/// 保存元信息（文件名与 cpp_meta）。
struct TrainCheckpointMeta {
    std::string kind = "G";       ///< "G" / "D"
    std::int64_t global_step = 0;      ///< 文件名里的数字（normal 模式）
    std::int64_t epochs = 0;           ///< 本次训练的总 epoch 数
    std::int64_t save_every_epoch = 1;
    bool if_latest = false;
    /// 同次保存的 G/D 共用标识（R06）；空 = 不写该扩展字段（旧行为）。
    std::string save_id;
    /// 保存时训练是否启用 GAN（R06）；写入 cpp_meta.gan_enabled。
    bool gan_enabled = false;
};

/// optimizer（要求 AdamW）→ 官方 Python optimizer.state_dict() 兼容 Value。
/// 参数上没有 state 的会被跳过（与 Python 一致：首步前/无梯度的参数没有 state）。
rvc::io::Value optimizer_state_value(torch::optim::Optimizer& optimizer);

/// 从官方 optimizer.state_dict() 结构恢复 optimizer（param_groups + 每参数 state）。
/// 校验：param_group 数一致、state 的整数键在 [0, 参数总数)、state 内张量可转成参数 dtype/device。
std::expected<void, std::string> restore_optimizer_state(torch::optim::Optimizer& optimizer,
                                                         const rvc::io::Value& value);

/// 写官方格式训练检查点（zip+pickle，Python torch.load 可读）。
/// 原子发布：先写同目录临时文件并校验关闭状态，再原子替换正式文件；失败不留下半截正式文件。
std::expected<void, std::string> save_train_checkpoint(const std::filesystem::path& path,
                                                       const TrainCheckpoint& checkpoint,
                                                       const TrainCheckpointMeta& meta);

/// 读官方格式训练检查点（校验 model/iteration/optimizer/learning_rate 四键）。
std::expected<TrainCheckpoint, std::string> load_train_checkpoint(
    const std::filesystem::path& path);

std::expected<std::unordered_map<std::string, torch::Tensor>, std::string>
load_pretrained_training_model(const std::filesystem::path& path);

/// optimizer.state() 里的 state 条目数 / 最大 step（用于日志与测试验证恢复结果）。
std::int64_t optimizer_state_count(const torch::optim::Optimizer& optimizer);
std::int64_t optimizer_max_step(const torch::optim::Optimizer& optimizer);

}  // namespace rvc::train

}
