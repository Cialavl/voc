export module gsv.t2s.plan;
import std;

export extern "C++" {

// ============================================================================
// T2S 批次规划
//
// 批量推理的「文本 chunk 分组」纯逻辑，逐行复刻官方
// GPT_SoVITS/TTS_infer_pack/TTS.py::to_batch（:956-1069）：
//   * split_bucket=True：按 len(norm_text) 升序排序，再用
//       score = batch[(pos_end-pos)//2] / (batch.mean()+1e-8)
//     做贪心切批：score >= threshold 或批内仅 1 条才收下，否则批尾 -1 继续试。
//   * split_bucket=False：按原顺序每 batch_size 条一组。
//
// 该分组只影响 T2S 的批采样；VITS/CFM 对 v5 仍是逐条串行（官方同样如此）。
// 不做任何模型/张量操作，可单测。
// ============================================================================

namespace gsv::pipeline {

struct BatchGroup {
    // 原 chunk 下标（batch 内顺序 == 该 vector 顺序；split_bucket 时按长度升序）
    std::vector<std::size_t> indices;
};

struct BatchPlanOptions {
    int batch_size = 1;         // 官方 batch_size（<1 视为 1）
    double threshold = 0.75;    // 官方 batch_threshold
    bool split_bucket = true;   // 官方 split_bucket
};

// norm_lengths[i] = 第 i 个文本 chunk 的 len(norm_text)（官方 to_batch 用它做分桶）
// 返回值覆盖 [0, n) 的每个下标恰好一次；vector 顺序 = 处理顺序（官方 batch_index_list 顺序）。
std::vector<BatchGroup> plan_text_batches(const std::vector<std::int64_t>& norm_lengths,
                                          const BatchPlanOptions& options);

// 官方 TTS.py:1071-1087::recovery_order 的等价：把「按 batch 处理顺序」的结果还原为原下标顺序。
// batches.size() 必须等于 groups.size()，且 batches[b].size() == groups[b].indices.size()。
template <typename T>
std::vector<T> recovery_order(const std::vector<std::vector<T>>& batches,
                              const std::vector<BatchGroup>& groups) {
    std::size_t total = 0;
    for (const BatchGroup& group : groups) total += group.indices.size();
    std::vector<T> ordered;
    ordered.reserve(total);
    for (std::size_t b = 0; b < groups.size(); ++b) {
        const BatchGroup& group = groups[b];
        for (std::size_t j = 0; j < group.indices.size(); ++j) {
            const std::size_t target = group.indices[j];
            if (target >= total) {
                continue;
            }
            if (ordered.size() <= target) ordered.resize(target + 1);
            ordered[target] = batches[b][j];
        }
    }
    return ordered;
}

}  // namespace gsv::pipeline

// ============================================================================
// SDPA 后端设置
//
// LibTorch SDPA 后端开关（评估「C++ 用 torch SDPA」与官方 flash-attn 的差异，见 docs/api.md）。
// 官方 GPT-SoVITS 通过第三方 flash_attn 库的 flash_attn_with_kvcache；C++ 不引入该库，
// 只用 LibTorch at::scaled_dot_product_attention。本开关让 C++ 能强制/禁用 flash、
// mem-efficient、math、cudnn 四种后端，用于：
//   1) --sdpa-probe 实测 LibTorch 是否命中 CUDA fused（flash）kernel；
//   2) --infer --sdpa-backend math|flash|... 做数值/性能 A/B。
// 本头文件不 include torch（main.cpp 可用）。
// ============================================================================

namespace gsv::pipeline {

// name: auto（LibTorch 默认：flash+mem_efficient+math+cudnn 全开）/ flash / mem-efficient /
//       math / cudnn（只保留该后端；其余组合不支持，保持简单可复现）。失败返回 false + error。
bool set_sdpa_backend(std::string_view name, std::string* error);

// 当前四个后端的 user-enabled 状态，一行文本
std::string sdpa_backend_summary();

}  // namespace gsv::pipeline

// ============================================================================
// SDPA 后端探测
//
// --sdpa-probe：在 CUDA 上对 LibTorch SDPA 的四种后端做计时 + 数值对比，
// 用来回答「C++ SDPA 是否已经命中 CUDA flash/mem-efficient kernel、与官方 flash-attn 差在哪」。
// 本头文件不 include torch（main.cpp 可用）；CPU 构建直接打印跳过信息。
// ============================================================================

namespace gsv::pipeline {

int run_sdpa_probe(int device_index);

}  // namespace gsv::pipeline

}
