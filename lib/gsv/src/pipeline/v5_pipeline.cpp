// ============================================================================
// gsv_cpp —— src/pipeline/v5_pipeline.cpp
//
// 兼容层：保留原有 run_v5_pipeline 单次调用 API（run-bundle/probe 等旧入口用），
// 内部改用常驻会话 V5Session —— 单次调用时等价于「加载全部模块 -> 参考音预处理 -> 合成」。
// 需要多次请求/缓存参考音时请直接使用 V5Session（见 pipeline/v5_session.hpp）。
//
// 所有随机性只来自两处：t2s 的采样（manual_seed(seed) 之后）与 cfm 的初始噪声 x0
// （紧随 t2s 之后从同一 RNG 流取，与 Python 参考实现的调用顺序一致）。
// ============================================================================
#include "pipeline/v5_pipeline.hpp"

#include "pipeline/v5_session.hpp"

#include "core/log.hpp"
#include "model/compare.hpp"
#include "model/torch_env.hpp"

namespace gsv::pipeline {

PipelineOutput run_v5_pipeline(const std::filesystem::path& models_dir, const PipelineInputs& inputs,
                               const PipelineOptions& options) {
    gsv::model::initialize();
    gsv::log::info("输入 phones0={} phones1={} bert0={} bert1={} top_k={} seed={}",
                   gsv::model::shape_string(inputs.phones0), gsv::model::shape_string(inputs.phones1),
                   gsv::model::shape_string(inputs.bert0), gsv::model::shape_string(inputs.bert1),
                   gsv::model::shape_string(inputs.top_k), inputs.seed);
    V5Session session(models_dir);
    ReferenceCache reference =
        session.prepare_reference(inputs.ref16k, inputs.ref32k, inputs.phones0, options.ssl_silence_samples);
    return session.synthesize(reference, inputs, options);
}

}  // namespace gsv::pipeline
