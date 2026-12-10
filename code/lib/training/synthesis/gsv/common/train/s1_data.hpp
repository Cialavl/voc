// ============================================================================
// gsv_cpp —— src/train/s1_data.hpp
//
// S1（GPT/AR）微调：训练数据特征构建（真实音频 -> 训练张量）
//
// 入口 A（推荐，口官方预处理产物）：--train-s1-data --exp-dir <exp> --out <dir>
//   读 2-name2text.txt（phones）+ 3-bert/<name>.pt（音素级 BERT）+ 6-name2semantic.tsv
//   （25Hz 语义 token），并完整复刻官方 AR/data/dataset.py::Text2SemanticDataset 的过滤：
//     * semantic 帧数 > max_sec*hz（54s*25Hz=1350）丢弃
//     * phoneme 数 > max_sec*hz/2.5（=540）丢弃
//     * phoneme/sec 不在 [min_ps_ratio=3, max_ps_ratio=25] 丢弃
//     * 过滤后 <100 条时按 max(2, int(100/n)) 复制（dataset.py:179-188）
//     * 3-bert 缺失 -> BERT 特征置零（dataset.py:224-231 + collate 零填充）
//
// 入口 B（fallback）：--train-s1-data --manifest <manifest.tsv> --out <dir>
//   manifest.tsv 每行：name<TAB>text<TAB>wav16k_path（前端就地出 phones/bert，ssl.pt+vq.pt 出语义）
//   —— 除 BERT/语义的来源不同外，过滤规则与入口 A 完全一致。
//
// 产物：
//   features.pt   平铺 tensor 序列 [phones_i, bert_i, semantic_i] * N
//                   phones     int64 [Lx]
//                   bert       fp32  [1024, Lx]（已按 word2ph 展开到音素级；缺失时全 0）
//                   semantic   int64 [Ly]（VQ 语义 token，25 Hz）
//   index.tsv     name<TAB>val_flag<TAB>phones_len<TAB>semantic_len
// ============================================================================
#pragma once

#include "train/training_control.hpp"
#include <filesystem>

namespace gsv::train {

struct S1DataOptions {
    // 二选一：exp_dir 优先；为空时走 manifest
    std::filesystem::path exp_dir;      // 官方预处理产物（2-name2text / 3-bert / 6-name2semantic）
    std::filesystem::path manifest;     // fallback manifest.tsv
    std::filesystem::path base_models;  // ssl.pt / vq.pt / bert.pt 所在目录（默认 v5turbo）
    std::filesystem::path data_dir;     // 前端数据目录（默认 out/models/frontend；symbols.bin 也在这里）
    std::filesystem::path out_dir;      // features.pt + index.tsv
    bool cuda = false;                  // SSL/VQ 是否放 GPU（bert 固定 CPU；exp-dir 模式不使用模型）
    int val_every = 10;                 // 每 N 条取 1 条做验证集（0 = 不取；本地便利，官方无 val split）

    // 官方 AR/data/dataset.py 过滤参数（GPT_SoVITS/configs/s1longer-v2.yaml: max_sec=54；
    // hz=25 来自 webui 设置的 os.environ["hz"]="25hz"）
    double max_sec = 54.0;
    double hz = 25.0;
    double min_ps_ratio = 3.0;
    double max_ps_ratio = 25.0;
    std::filesystem::path phoneme_path, semantic_path;
};

int run_s1_build_data(const S1DataOptions& options, const TrainingControl& control = {});

}  // namespace gsv::train
