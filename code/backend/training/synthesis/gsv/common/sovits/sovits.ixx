export module gsv.training.sovits;
import std;
import gsv.training.control;
import gsv.training.job;

export extern "C++" {

namespace torch::jit { struct Module; }

namespace gsv::train {

// Replace the exported DiT block calls with native, RNG-preserving autograd checkpoints.
std::size_t enable_s2_checkpointing(torch::jit::Module& model);
void disable_s2_checkpointing(torch::jit::Module& model);

}

// ============================================================================
// gsv_cpp —— src/train/s2_finetune.hpp
//
// S2（SoVITS v5turbo / SynthesizerTrnV3）微调：在 s2_train_fwd.pt（可微 TorchScript 训练前向）
// 上做 C++ 训练循环。
//   --train-s2 --features <dir> --models <train 目录> --out <dir> [--epochs N] [--batch B]
//              [--lr 1e-4] [--device cpu|cuda] [--max-steps N]
//
// 与官方（GPT-SoVITS/GPT_SoVITS/s2_train_v3.py:170-175,240-245,280-282,307,333-334,411-470 与
// s2_train_v3_lora.py 同口径；超参见 configs/s2.json）对齐的训练循环口径：
//   1) AdamW：lr=1e-4、betas=(0.8,0.99)、eps=1e-9、weight_decay=0.01（官方默认）；
//      filter(p.requires_grad) 只更新 requires_grad 的参数（导出图已冻结 ssl_proj/quantizer/enc_p）；
//   2) 学习率调度 ExponentialLR(gamma=0.999875)，每个 epoch step 一次；官方实现等价于
//      「第 e 个 epoch（1 基）使用 lr = base * gamma^e」（s2_train_v3.py:240-245 构造后先补步，
//      再每 epoch 末尾 step）——本实现直接按公式取 lr，并在续训时保持同一口径；
//   3) 训练前 module.train()（DiT / ref_enc / WN 的 dropout 0.1 生效），验证/导出前 module.eval()；
//   4) 保存 G_<global_step>.pth：{"model","iteration","optimizer","learning_rate"}（官方
//      utils.save_checkpoint 的键；optimizer 为 AdamW state_dict 结构，另带 param_names 便于
//      C++ 按参数名恢复）；默认自动读 out_dir 中 global_step 最大的 G_*.pth 续训；
//   5) 全参微调与 V5 S2 LoRA 微调。
//
// 产物：s2_finetuned.pt（TorchScript 模块，tools/py/export_s2_finetuned.py 用）
//       s2_best.pt（val 最优） / G_<global_step>.pth（可续训 ckpt） / train_report.txt
// ============================================================================

namespace gsv::train {

struct S2FinetuneOptions {
    std::filesystem::path features_dir;
    std::filesystem::path train_models;
    std::filesystem::path out_dir;
    std::filesystem::path save_weight_dir;
    std::string experiment_name = "s2_lora";
    int epochs = 3;
    int batch = 1;
    // 官方 configs/s2.json train.*
    double lr = 1.0e-04;
    double beta1 = 0.8;
    double beta2 = 0.99;
    double eps = 1.0e-09;
    double weight_decay = 0.01;
    double lr_gamma = 0.999875;  // ExponentialLR gamma（每 epoch step）
    bool cuda = false;
    std::string devices;
    int seed = 20261122;
    int log_every = 1;
    int max_steps = 0;
    bool use_grad_ckpt = false;
    // 官方 v5 唯一训练入口是 s2_train_v3_lora.py（LoRA，webui.py:544-547 把非 v1/v2/Pro 一律路由到它），
    // 因此 C++ 默认 rank=32 与官方一致；全参训练用 --full-param / --lora-rank 0 显式选择。
    int lora_rank = 32;
    std::string lora_version;
    std::filesystem::path lora_base;
    std::filesystem::path full_base;
    bool save_inference_weights = true;
    bool lora_weights_at_checkpoint = false;

    // ---- 训练精度 / 数据加载（官方口径见注释）----
    // AMP：官方 configs/s2.json:14 fp16_run=true，s2_train_v3_lora.py:234,316-334 autocast+GradScaler
    AmpMode amp = AmpMode::Auto;
    // 官方 s2_train_v3_lora.py:136-150 / AR/data/data_module.py:57-60：num_workers=4, prefetch_factor=2
    int data_workers = 4;
    // 官方 module/data_utils.py:976-1071 DistributedBucketSampler（boundaries 32..1000, shuffle=True）
    bool bucket_sampler = true;
    bool shuffle = true;

    // 续训 / ckpt
    bool resume = true;                 // 自动读 out_dir 中 global_step 最大的 G_*.pth
    std::filesystem::path resume_from;  // 非空则显式指定（优先）
    bool save_full_ckpt = true;
    bool keep_latest_ckpt = false;
    int full_ckpt_every_epochs = 1;

    // 模式切换验证（train() vs eval()，含 dropout 子模块数值探测）
    bool verify_train_mode = true;
};

int run_s2_finetune(const S2FinetuneOptions& options, const TrainingControl& control = {});
int run_experiment_finetune(S2FinetuneOptions options, const std::filesystem::path& experiment,
                           const std::filesystem::path& frontend);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/s2_poc.hpp
//
// M5-a POC：S2（SoVITS v5turbo / SynthesizerTrnV3）训练前向 = 可微 TorchScript 的
// C++ 训练链路验证入口。
//   --train-poc-s2 [--models <dir>]
// 目录下需要 tools/py/export_s2_train.py 的四个产物：
//   s2_train_fwd.pt / s2_train_probe.pt / s2_config.json / (s2_export_meta.json 只人读)
// ============================================================================

namespace gsv::train {

struct S2PocOptions {
    // --models 指定的目录（默认 <工程根>/out/models/train）
    std::filesystem::path models_dir;
};

// 返回 0：全部校验通过；1：有校验项失败（详细结果已打印）；异常由 main 统一兜底
int run_s2_poc(const S2PocOptions& options);

}  // namespace gsv::train

}
