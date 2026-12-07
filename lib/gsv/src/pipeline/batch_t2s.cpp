#include "pipeline/batch_t2s.hpp"
#include "pipeline/batch_decode.hpp"
#include "pipeline/batch_cuda_eager.hpp"
#include "pipeline/t2s_attention.hpp"
#include "pipeline/t2s_cuda_graph.hpp"

#include <torch/script.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/log.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "model/compare.hpp"
#include "model/gpt_checkpoint.hpp"
#include "model/script_module.hpp"

namespace gsv::pipeline {
namespace {

constexpr std::int64_t kBertDim = 1024;

torch::Tensor as_2d_phones(const torch::Tensor& tensor, const char* what) {
    torch::Tensor out = tensor.to(torch::kLong).to(torch::kCPU).contiguous();
    if (out.dim() == 2 && out.size(0) == 1) return out;
    if (out.dim() == 1) return out.unsqueeze(0);
    throw std::runtime_error(std::string(what) + " 形状异常（期望 [1,T]）: " + gsv::model::shape_string(out));
}

torch::Tensor as_bert(const torch::Tensor& tensor, std::int64_t phones, const char* what) {
    torch::Tensor out = tensor.to(torch::kFloat32).to(torch::kCPU).contiguous();
    if (out.dim() == 2 && out.size(1) == phones) return out;  // [1024, T]
    throw std::runtime_error(std::string(what) + " 形状异常（期望 [1024," + std::to_string(phones) +
                             "]）: " + gsv::model::shape_string(out));
}

bool can_prune(torch::jit::Module& module) {
    if (!module.hasattr("t2s_transformer") || !module.find_method("_sample_next") ||
        !module.find_method("_audio_step_pos")) return false;
    auto transformer = module.attr("t2s_transformer").toModule();
    return transformer.find_method("process_prompt").has_value() &&
           transformer.find_method("decode_next_token").has_value();
}

}  // namespace

struct BatchT2S::Impl {
    BatchT2SOptions options;
    std::filesystem::path path;  // 实际加载的图（CUDA 时优先 t2s_batch_gpu_half.pt）
    gsv::model::ScriptModule module;
    T2SCudaGraphCache graph_cache;
    std::unique_ptr<BatchCudaEager> cuda_eager;
    bool loaded = false;
    // 实际生效的设备/精度（加载后有效）
    torch::Device device{torch::kCPU};
    bool effective_cuda = false;
    bool effective_half = false;

    static bool file_exists(const std::filesystem::path& file) {
        std::error_code ec;
        return std::filesystem::is_regular_file(file, ec);
    }

    std::filesystem::path pick_path() const {
        const std::filesystem::path base = options.models_dir / "t2s_batch.pt";
        if (options.use_cuda && options.prefer_gpu_graph) {
            const std::filesystem::path gpu = options.models_dir / "t2s_batch_gpu_half.pt";
            if (file_exists(gpu)) return gpu;
        }
        return base;
    }

    bool cuda_runtime_ok() const {
#ifdef GSV_WITH_CUDA
        return torch::cuda::is_available();
#else
        return false;
#endif
    }

    void ensure_loaded() {
        if (loaded) return;
        if (!file_exists(path)) {
            throw std::runtime_error("缺少 batch T2S 图 " + gsv::utf8::to_utf8(options.models_dir / "t2s_batch.pt") +
                                     "（用 tools/py/export_v5.py --batch / --batch-only 导出）");
        }
        const core::Stopwatch timer;
        module = gsv::model::ScriptModule::load(path);
        if (options.gpt_checkpoint) options.gpt_checkpoint->apply(module.module());
        if (options.use_cuda) {
            if (!cuda_runtime_ok()) {
                gsv::log::warn("[batch] 请求 CUDA 但当前构建/环境 CUDA 不可用 → batch T2S 回退 CPU fp32");
            } else {
                try {
                    device = torch::Device(torch::kCUDA, options.device_index);
                    module.to_device(device);
                    if (options.half) {
                        module.to_half();
                    }
                    effective_cuda = true;
                    effective_half = options.half;
                } catch (const std::exception& exc) {
                    gsv::log::warn("[batch] t2s_batch 搬 CUDA 失败（回退 CPU fp32）：{}", exc.what());
                    module = gsv::model::ScriptModule::load(options.models_dir / "t2s_batch.pt");
                    if (options.gpt_checkpoint) options.gpt_checkpoint->apply(module.module());
                    path = options.models_dir / "t2s_batch.pt";
                    device = torch::Device(torch::kCPU);
                    effective_cuda = false;
                    effective_half = false;
                }
            }
        }
        if (effective_cuda) configure_t2s_attention(module.module());
        loaded = true;
        gsv::log::info("[batch] t2s_batch 图加载完成（{}，{:.2f} MB，{}，{:.2f}s）",
                       gsv::utf8::to_utf8(path.filename()),
                       static_cast<double>(std::filesystem::file_size(path)) / 1048576.0, device_note(),
                       timer.elapsed());
    }

    std::string device_note() const {
        if (!effective_cuda) return "CPU fp32";
        return effective_half ? "CUDA fp16" : "CUDA fp32";
    }

    bool available() const {
        return file_exists(options.models_dir / "t2s_batch.pt") ||
               file_exists(options.models_dir / "t2s_batch_gpu_half.pt");
    }
};

BatchT2S::BatchT2S(BatchT2SOptions options) {
    impl_ = std::make_unique<Impl>();
    impl_->options = std::move(options);
    impl_->path = impl_->pick_path();
}

BatchT2S::~BatchT2S() = default;
BatchT2S::BatchT2S(BatchT2S&&) noexcept = default;
BatchT2S& BatchT2S::operator=(BatchT2S&&) noexcept = default;

bool BatchT2S::available() const { return impl_->available(); }
std::filesystem::path BatchT2S::module_path() const { return impl_->path; }
bool BatchT2S::loaded() const { return impl_->loaded; }
bool BatchT2S::using_gpu() const { return impl_->effective_cuda; }
bool BatchT2S::using_half() const { return impl_->effective_half; }
std::string BatchT2S::device_note() const { return impl_->device_note(); }

void BatchT2S::warm_up() { impl_->ensure_loaded(); }

double BatchT2S::resident_megabytes() const {
    if (!impl_->loaded) return 0.0;
    double bytes = 0.0;
    for (const auto& parameter : impl_->module.module().parameters()) {
        bytes += static_cast<double>(parameter.numel()) * static_cast<double>(parameter.element_size());
    }
    for (const auto& buffer : impl_->module.module().buffers()) {
        bytes += static_cast<double>(buffer.numel()) * static_cast<double>(buffer.element_size());
    }
    return bytes / 1048576.0;
}

BatchT2SResult BatchT2S::run(const BatchT2SRequest& request) {
    impl_->ensure_loaded();
    if (request.items.empty()) {
        throw std::runtime_error("batch T2S: items 为空");
    }
    const std::int64_t batch = static_cast<std::int64_t>(request.items.size());
    const typename std::vector<BatchT2SItem>::size_type item_count = request.items.size();

    // 参考文本（prompt phones/bert）与 prompt_semantic 只取第 0 行（batch 内 expand）
    const torch::Tensor prompt_semantic = as_2d_phones(request.prompt_semantic, "prompt_semantic");
    const torch::Tensor phones0 = as_2d_phones(request.phones0, "phones0");
    torch::Tensor bert0 = request.bert0.to(torch::kFloat32).to(torch::kCPU).contiguous();
    if (bert0.dim() == 3 && bert0.size(0) == 1) bert0 = bert0.squeeze(0);
    const std::int64_t prompt_phones = phones0.size(1);
    bert0 = as_bert(bert0, prompt_phones, "bert0");

    // 逐项目标文本 + 左侧 pad 到 Lmax 的 all_phones/all_bert
    std::vector<torch::Tensor> item_phones(item_count);
    std::vector<torch::Tensor> item_bert(item_count);
    std::vector<std::int64_t> lengths(item_count);
    std::int64_t max_len = 0;
    for (typename std::vector<BatchT2SItem>::size_type i = 0; i < item_count; ++i) {
        item_phones[i] = as_2d_phones(request.items[i].phones1, "phones1");
        const std::int64_t phones = item_phones[i].size(1);
        item_bert[i] = as_bert(request.items[i].bert1, phones, "bert1");
        lengths[i] = prompt_phones + phones;
        max_len = std::max(max_len, lengths[i]);
    }
    if (max_len <= 0) {
        throw std::runtime_error("batch T2S: 音素序列全为空");
    }

    torch::Tensor all_phones = torch::zeros({batch, max_len}, torch::dtype(torch::kLong));
    torch::Tensor all_bert = torch::zeros({batch, kBertDim, max_len}, torch::dtype(torch::kFloat32));
    torch::Tensor all_phones_len = torch::zeros({batch}, torch::dtype(torch::kLong));
    for (typename std::vector<BatchT2SItem>::size_type i = 0; i < item_count; ++i) {
        const std::int64_t offset = max_len - lengths[i];
        all_phones[static_cast<std::int64_t>(i)].narrow(0, offset, lengths[i]).copy_(torch::cat({phones0[0], item_phones[i][0]}, 0));
        const torch::Tensor bert_row = torch::cat({bert0, item_bert[i]}, 1);  // [1024, len]
        all_bert[static_cast<std::int64_t>(i)].narrow(1, offset, lengths[i]).copy_(bert_row);
        all_phones_len[static_cast<std::int64_t>(i)] = lengths[i];
    }
    torch::Tensor prompt_expanded = prompt_semantic.expand({batch, prompt_semantic.size(1)}).contiguous();

    const core::Stopwatch timer;
    // The source uses the ordinary SDPA decoder when both optional accelerators are disabled.
    if (impl_->effective_half && !request.use_flash_attention &&
        !T2SCudaGraph::available(request.use_cuda_graph, impl_->device) &&
        can_prune(impl_->module.module()) && BatchCudaEager::available()) {
        try {
            if (!impl_->cuda_eager) impl_->cuda_eager = std::make_unique<BatchCudaEager>(impl_->options,impl_->path);
            auto result = impl_->cuda_eager->run(request,all_phones,all_phones_len,all_bert,prompt_expanded);
            result.seconds = timer.elapsed();
            return result;
        } catch (...) {
            impl_->cuda_eager.reset();
            throw;
        }
    }
    if (impl_->effective_cuda) {
        // 输入搬到 GPU（task-34）：phones/长度/prompt 为 long，原样搬；all_bert 保持 fp32
        // （图内 bert_proj 前按权重 dtype 转换，fp32/fp16 图都成立）。
        all_phones = all_phones.to(impl_->device);
        all_phones_len = all_phones_len.to(impl_->device);
        all_bert = all_bert.to(impl_->device);
        prompt_expanded = prompt_expanded.to(impl_->device);
    }
    const c10::InferenceMode guard;
    const T2SAttentionScope attention(request.use_flash_attention);
    auto& graph = impl_->module.module();
    if (can_prune(graph)) {
        auto result = decode_pruned(graph, request, impl_->graph_cache, all_phones, lengths, all_bert, prompt_expanded);
        result.seconds = timer.elapsed();
        return result;
    }
    std::vector<torch::jit::IValue> args;
    args.reserve(8);
    args.emplace_back(all_phones);
    args.emplace_back(all_phones_len);
    args.emplace_back(all_bert);
    args.emplace_back(prompt_expanded);
    args.emplace_back(request.top_k);
    args.emplace_back(request.top_p);
    args.emplace_back(request.temperature);
    args.emplace_back(request.repetition_penalty);
    torch::jit::IValue output = graph.forward(std::move(args));

    torch::Tensor tokens;
    torch::Tensor counts;
    if (output.isTuple() && output.toTuple()->elements().size() == 2 &&
        output.toTuple()->elements()[0].isTensor() && output.toTuple()->elements()[1].isTensor()) {
        tokens = output.toTuple()->elements()[0].toTensor().to(torch::kCPU).to(torch::kLong);
        counts = output.toTuple()->elements()[1].toTensor().to(torch::kCPU).to(torch::kLong);
    } else {
        throw std::runtime_error("t2s_batch 输出应为 (tokens[B,T], counts[B]) 两个张量");
    }
    if (tokens.dim() != 2 || counts.dim() != 1 || tokens.size(0) != batch || counts.size(0) != batch) {
        throw std::runtime_error("t2s_batch 输出形状异常: tokens=" + gsv::model::shape_string(tokens) +
                                 " counts=" + gsv::model::shape_string(counts));
    }

    BatchT2SResult result;
    result.max_len = tokens.size(1);
    result.seconds = timer.elapsed();
    result.pred_semantic.reserve(item_count);
    result.token_counts.reserve(item_count);
    for (typename std::vector<BatchT2SItem>::size_type i = 0; i < item_count; ++i) {
        const std::int64_t count = counts[static_cast<std::int64_t>(i)].item<std::int64_t>();
        if (count <= 0 || count > tokens.size(1)) {
            throw std::runtime_error("t2s_batch 第 " + std::to_string(i) + " 行 token 数异常: " +
                                     std::to_string(count) + " / Tmax=" + std::to_string(tokens.size(1)));
        }
        torch::Tensor pred = tokens[static_cast<std::int64_t>(i)]
                                 .narrow(0, tokens.size(1) - count, count)
                                 .to(torch::kCPU)
                                 .contiguous()
                                 .reshape({1, 1, count});
        result.pred_semantic.push_back(std::move(pred));
        result.token_counts.push_back(count);
    }
    return result;
}

}  // namespace gsv::pipeline
