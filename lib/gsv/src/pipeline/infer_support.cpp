#include "pipeline/infer_support.hpp"

#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "model/compare.hpp"
#include "model/script_module.hpp"

#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/python/update_graph_executor_opt.h>

namespace gsv::pipeline {
namespace {

torch::Tensor tensor_i64(const std::vector<std::int64_t>& values, bool add_batch_dim) {
    auto tensor = torch::from_blob(const_cast<std::int64_t*>(values.data()),
                                   {static_cast<std::int64_t>(values.size())},
                                   torch::TensorOptions().dtype(torch::kLong))
                      .clone();
    return add_batch_dim ? tensor.unsqueeze(0) : tensor;
}

torch::Tensor tensor_i32(const std::vector<std::int32_t>& values) {
    return torch::from_blob(const_cast<std::int32_t*>(values.data()),
                            {static_cast<std::int64_t>(values.size())},
                            torch::TensorOptions().dtype(torch::kInt32))
        .clone();
}

// 环境开关：未设置用默认；"0"/"false"/"off" 视为关（A/B 隔离用）。
bool env_flag(const char* name, bool default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return default_value;
    }
    const std::string text(value);
    return !(text == "0" || text == "false" || text == "off" || text == "OFF");
}

}  // namespace

BertLoadResult load_bert_module(const BertLoadOptions& options) {
    const model::EncoderWeights source(options.weights_source);
    const auto load = [&](const std::filesystem::path& path) {
        auto graph = model::ScriptModule::load(path);
        source.apply(graph, "bert.");
        return graph;
    };
    BertLoadResult result;
    result.module = load(options.cpu_path);
    result.note = "CPU-fp32";
    if (!options.use_cuda) {
        return result;
    }
    if (!env_flag("GSV_BERT_GPU", true)) {
        gsv::log::info("BERT: GSV_BERT_GPU=0 -> 强制 CPU fp32（A/B 用）");
        return result;
    }
    std::error_code ec;
    if (options.gpu_path.empty() || !std::filesystem::is_regular_file(options.gpu_path, ec)) {
        gsv::log::warn("BERT: CUDA 会话但缺 bert_gpu.pt（export_v5.py --device-safe），回退 CPU fp32");
        return result;
    }
    const torch::Device device(torch::kCUDA, options.device_index);
    try {
        result.module = load(options.gpu_path);
        result.module.to_device(device);
        result.on_gpu = true;
        result.note = "CUDA-fp32";
        gsv::log::info("BERT: 使用 device-safe 图 bert_gpu.pt -> CUDA fp32");
        // CUDA 上 graph executor 优化会让首次调用与后续差 1 ulp（half 实测；fp32 也会带来一次
        // 优化/autotune 开销），关闭优化（v5_session CUDA 路径同样口径）后逐字节一致且首调变快。
        torch::jit::setGraphExecutorOptimize(false);
        torch::jit::setTensorExprFuserEnabled(false);
        const auto probe_long = torch::TensorOptions().dtype(torch::kLong);
        const auto probe_ids = torch::zeros({1, 10}, probe_long).to(device);
        const auto probe_mask = torch::ones({1, 10}, probe_long).to(device);
        const auto probe_tt = torch::zeros({1, 10}, probe_long).to(device);
        const auto probe_w2p = torch::ones({8}, torch::TensorOptions().dtype(torch::kInt32)).to(device);
        const auto run_probe = [&]() { return result.module.forward({probe_ids, probe_mask, probe_tt, probe_w2p}); };
        // fp32 预热：把 CUDA kernel/图执行器的一次性开销挪到加载阶段（每 chunk 的 BERT 更快）
        const core::Stopwatch warm_timer;
        run_probe();
        gsv::log::info("BERT: CUDA fp32 warm-up {:.3f}s", warm_timer.elapsed());
        if (options.try_half && !env_flag("GSV_BERT_HALF", true)) {
            gsv::log::info("BERT: GSV_BERT_HALF=0 -> 强制 CUDA fp32（A/B 用）");
        } else if (options.try_half) {
            try {
                result.module.to_half();
                // 极小自检：ids[1,10] / mask / tt / word2ph[8]，跑两次要求逐元素一致；
                // 失败或非确定则回退 fp32（保证端到端同 seed md5 可复现）。
                const torch::Tensor feature = run_probe();
                const torch::Tensor feature2 = run_probe();
                if (feature.dim() != 2 || feature.size(0) != 8 || feature.size(1) != 1024) {
                    throw std::runtime_error("half 自检输出形状异常");
                }
                if (!feature.equal(feature2)) {
                    throw std::runtime_error("half 自检两次前向不一致（非确定）");
                }
                result.half = true;
                result.note = "CUDA-fp16";
                gsv::log::info("BERT: bert_gpu.pt -> CUDA half（自检输出 {}）",
                               gsv::model::shape_string(feature));
            } catch (const std::exception& error) {
                result.module.to_dtype(torch::kFloat32);
                gsv::log::warn("BERT: half 前向不支持，回退 CUDA fp32：{}", error.what());
            }
        }
    } catch (const std::exception& error) {
        gsv::log::warn("BERT: bert_gpu.pt CUDA 加载/搬移失败，回退 CPU fp32：{}", error.what());
        result = BertLoadResult{};
        result.module = load(options.cpu_path);
        result.note = "CPU-fp32";
    }
    return result;
}

TextFeature build_text_feature(const frontend::Chunk& chunk, gsv::model::ScriptModule& bert,
                               const model::EncoderVocabulary* vocab) {
    std::vector<std::int64_t> phones;
    std::vector<torch::Tensor> bert_parts;
    phones.reserve(chunk.phones.size());
    // 模块可能在 CUDA（device-safe bert_gpu.pt）且可能是 half：输入按模块 device/dtype 搬，
    // 输出统一回 CPU fp32 给 T2S（t2s 依赖 CPU 语义或 GPU 图自己的 dtype 逻辑）。
    const torch::Device bert_device = bert.device();
    const torch::ScalarType bert_dtype = bert.dtype();
    for (const frontend::Segment& segment : chunk.segments) {
        const std::int64_t seg_frames = static_cast<std::int64_t>(segment.phones.size());
        for (const std::int32_t id : segment.phones) {
            phones.push_back(static_cast<std::int64_t>(id));
        }
        if (segment.is_zh) {
            if (segment.input_ids.empty()) {
                throw std::runtime_error("zh 段缺少 BERT input_ids（前端内部错误）");
            }
            const auto ids =
                tensor_i64(vocab ? vocab->ids(segment.norm_text) :
                    std::vector<std::int64_t>(segment.input_ids.begin(), segment.input_ids.end()), true)
                    .to(bert_device);
            const auto mask =
                tensor_i64(std::vector<std::int64_t>(segment.attention_mask.begin(), segment.attention_mask.end()), true)
                    .to(bert_device);
            const auto token_types =
                tensor_i64(std::vector<std::int64_t>(segment.token_type_ids.begin(), segment.token_type_ids.end()), true)
                    .to(bert_device);
            const auto word2ph = tensor_i32(segment.word2ph).to(bert_device);
            const core::Stopwatch bert_timer;
            const torch::Tensor feature = bert.forward({ids, mask, token_types, word2ph});
            gsv::log::info("[bert] {} 设备={} {} tokens 耗时 {:.3f}s", bert_device.is_cuda() ? "cuda" : "cpu",
                           bert_dtype == torch::kHalf ? "half" : "fp32", seg_frames,
                           bert_timer.elapsed());
            if (feature.dim() != 2 || feature.size(0) != seg_frames || feature.size(1) != 1024) {
                throw std::runtime_error("bert 输出形状异常：" + std::to_string(feature.size(0)) + "x" +
                                         std::to_string(feature.size(1)));
            }
            // 统一回 CPU fp32（t2s 输入约定；bert 可能在 CUDA/half）
            bert_parts.push_back(feature.to(torch::kFloat32).to(torch::kCPU).contiguous());
        } else {
            bert_parts.push_back(torch::zeros({seg_frames, 1024}, torch::TensorOptions().dtype(torch::kFloat32)));
        }
    }
    if (phones.empty()) {
        throw std::runtime_error("文本特征为空（phones=0）");
    }
    TextFeature result;
    result.phones = tensor_i64(phones, true);
    result.bert = torch::cat(bert_parts, 0).contiguous();  // [T,1024]
    result.tokens = static_cast<std::int64_t>(phones.size());
    return result;
}

std::string normalize_prompt_text(std::string prompt_text, frontend::Lang prompt_lang) {
    // Python str.strip("\n") 只去掉首尾换行（含 \r\n 情况下的 \n；保留其它空白）
    while (!prompt_text.empty() && prompt_text.front() == '\n') prompt_text.erase(0, 1);
    while (!prompt_text.empty() && prompt_text.back() == '\n') prompt_text.pop_back();
    if (prompt_text.empty()) {
        return prompt_text;
    }
    // 官方 splits = {"，","。","？","！",",",".","?","!","~",":","：","—","…"}
    static constexpr std::string_view kSplits[] = {"\xEF\xBC\x8C", "\xE3\x80\x82", "\xEF\xBC\x9F", "\xEF\xBC\x81",
                                                  ",",          ".",          "?",          "!",
                                                  "~",          ":",          "\xEF\xBC\x9A", "\xE2\x80\x94",
                                                  "\xE2\x80\xA6"};
    for (const std::string_view split : kSplits) {
        if (prompt_text.size() >= split.size() &&
            std::string_view(prompt_text).substr(prompt_text.size() - split.size()) == split) {
            return prompt_text;
        }
    }
    prompt_text += (prompt_lang == frontend::Lang::en) ? "." : "。";
    return prompt_text;
}

torch::Tensor load_wav_1n(const std::filesystem::path& path, std::int64_t* sample_rate, const char* what) {
    core::WavAudio audio = core::read_wav(path);
    std::vector<float> mono = core::mix_to_mono(audio);
    std::int64_t frames = static_cast<std::int64_t>(mono.size());
    auto tensor = torch::from_blob(mono.data(), {1, frames}, torch::TensorOptions().dtype(torch::kFloat32)).clone();
    *sample_rate = audio.sample_rate;
    gsv::log::info("读取 {}: {} @ {} Hz, {:.2f} s", what, gsv::utf8::to_utf8(path), audio.sample_rate,
                   static_cast<double>(frames) / audio.sample_rate);
    return tensor;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取文本文件 " + gsv::utf8::to_utf8(path));
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    return text;
}

}  // namespace gsv::pipeline
