// ============================================================================
// gsv_cpp —— src/train/bucket_sampler.hpp
//
// 官方 S2 训练采样器 DistributedBucketSampler（GPT-SoVITS/GPT_SoVITS/module/data_utils.py:976-1071；
// s2_train_v3_lora.py:108-134 以 boundaries=[32,300,...,1000] 构造，shuffle=True）。
// 口径逐条复刻：
//   1) length = wav32k 字节数 / (2 * hop_length=640)（data_utils.py:590）= 32k spec 的 50Hz 帧数；
//   2) 按 boundaries 二分到桶；length <= 32 或 > 1000 的样本被**丢弃**（不在任何桶里）；
//   3) 空桶被移除（对应 boundary 一起移除）；
//   4) 每桶补到 num_replicas * batch_size 的整数倍（复制桶内下标）：
//        rem = (total_batch_size - len % total_batch_size) % total_batch_size
//   5) 每个 epoch：torch.Generator(manual_seed(epoch)) 对每桶 randperm，再对 batch 列表 randperm
//      （C++ 用同一 torch CPU 生成器，与 Python 逐 batch 可对拍）；
//   6) 每 batch_size 个下标一个 batch；num_replicas>1 时按 rank 切片（单进程 rank=0/1，本机单卡）。
// 该头文件 include torch（只有训练/测试 TU 使用）。
// ============================================================================
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace gsv::train {

struct BucketSamplerOptions {
    int batch_size = 1;
    // 官方 s2_train_v3_lora.py:111-130（1100..1900 被注释掉）
    std::vector<std::int64_t> boundaries{32, 300, 400, 500, 600, 700, 800, 900, 1000};
    bool shuffle = true;
    std::int64_t epoch = 0;  // 官方 DistributedSampler 用 epoch 播种（set_epoch）
    int num_replicas = 1;
    int rank = 0;
};

struct BucketSamplerResult {
    std::vector<std::vector<std::size_t>> batches;  // 每个 batch 的样本下标（已按官方顺序）
    std::vector<std::size_t> dropped;               // 落到 boundaries 之外的样本（官方直接丢弃）
    std::vector<std::int64_t> bucket_sizes;         // 每个有效桶的样本数（日志用）
};

BucketSamplerResult build_bucket_batches(const std::vector<std::int64_t>& lengths,
                                         const BucketSamplerOptions& options);

}  // namespace gsv::train
