#include "pipeline/batch_cuda_eager.hpp"
#include "pipeline/batch_cuda_protocol.hpp"
#include "model/gpt_checkpoint.hpp"
#include "model/script_module.hpp"
#include <ATen/Context.h>
#include <torch/serialize.h>
#include <mutex>
#include <sstream>

namespace gsv::pipeline {
namespace {
std::filesystem::path executable() { return model::NativeCudaPipe::executable(L"gsv_ar_cuda.exe"); }
} // namespace
bool BatchCudaEager::available() { return std::filesystem::is_regular_file(executable()); }

BatchCudaEager::BatchCudaEager(const BatchT2SOptions &options, const std::filesystem::path &path)
    : pipe_(executable(), path, options.device_index, options.half), device_(at::kCUDA, options.device_index) {
    const auto ready = pipe_.header();
    if (ready.channels != 0 || ready.frames != ar_wire::version)
        throw std::runtime_error("Incompatible native CUDA AR runtime");
    if (options.gpt_checkpoint) {
        auto snapshot = model::ScriptModule::load(path);
        options.gpt_checkpoint->apply(snapshot.module());
        std::ostringstream stream(std::ios::binary);
        snapshot.module().save(stream);
        const auto bytes = stream.view();
        const ar_wire::Request command{ar_wire::Command::replace_model, static_cast<int64_t>(bytes.size())};
        pipe_.send(&command, sizeof(command));
        pipe_.send(bytes.data(), bytes.size());
        const auto updated = pipe_.header();
        if (updated.channels || updated.frames)
            throw std::runtime_error("Invalid native AR checkpoint acknowledgement");
    }
}

BatchT2SResult BatchCudaEager::run(const BatchT2SRequest &r, const torch::Tensor &phones,
                                   const torch::Tensor &lengths, const torch::Tensor &bert,
                                   const torch::Tensor &prompt) {
    auto generator = at::globalContext().defaultGenerator(device_);
    // The secondary CUDA runtime advances the same per-device random sequence as the caller.
    // Reserve its turn until the exact post-sampling offset is known from EOS and row pruning.
    std::unique_lock lock(generator.mutex());
    auto values = c10::ivalue::Tuple::create({phones, lengths, bert, prompt, r.top_k, r.top_p, r.temperature,
                                              r.repetition_penalty, generator.get_state()});
    auto bytes = torch::pickle_save(values);
    const ar_wire::Request cmd{ar_wire::Command::decode, static_cast<int64_t>(bytes.size())};
    pipe_.send(&cmd, sizeof(cmd));
    pipe_.send(bytes.data(), bytes.size());
    const auto header = pipe_.header();
    if (header.channels != 0 || header.frames <= 0 || header.frames > INT32_MAX)
        throw std::runtime_error("Invalid native AR batch reply");
    bytes.resize(static_cast<size_t>(header.frames));
    pipe_.receive(bytes.data(), bytes.size());
    const auto decoded = torch::pickle_load(bytes).toTuple();
    const auto &out = decoded->elements();
    auto rows = out.at(0).toTensorList().vec();
    if (rows.size() != static_cast<size_t>(phones.size(0)))
        throw std::runtime_error("Invalid native AR row count");
    generator.set_state(out.at(3).toTensor());
    lock.unlock();
    BatchT2SResult result;
    result.decode_rows = out.at(1).toInt();
    result.unpruned_decode_rows = out.at(2).toInt();
    for (auto &row : rows) {
        const auto count = row.numel();
        result.max_len = std::max(result.max_len, count);
        result.token_counts.push_back(count);
        result.pred_semantic.push_back(std::move(row));
    }
    return result;
}
} // namespace gsv::pipeline
