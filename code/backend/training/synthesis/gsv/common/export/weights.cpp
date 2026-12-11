module;
#include <torch/script.h>
#include <torch/types.h>

module gsv.training.weights;
import std;
import gsv.core;
import gsv.training.publication;
import gsv.training.sovits;
import gsv.time;
import gsv.utf8.paths;

extern "C++" {
namespace gsv::train {
namespace fs = std::filesystem;
namespace {
using c10::IValue;
using IDict = c10::Dict<IValue, IValue>;

IDict make_dict() {
    return IDict(c10::AnyType::get(), c10::AnyType::get());
}

void put(IDict& dict, std::string_view key, IValue value) {
    dict.insert(IValue(std::string(key)), std::move(value));
}

std::string megabytes_text(const fs::path& path) {
    std::error_code ec;
    const std::uintmax_t bytes = fs::file_size(path, ec);
    if (ec) {
        return "? MB";
    }
    return std::format("{:.1f} MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
}

} // namespace

void write_training_pickle(const fs::path& path, const IValue& value, std::string_view zip_marker) {
    std::vector<char> bytes = torch::jit::pickle_save(value);
    if (!zip_marker.empty()) {
        if (zip_marker.size() != 2 || bytes.size() < 2 || bytes[0] != 'P' || bytes[1] != 'K') {
            throw std::runtime_error("无法写入 S2 LoRA 版本头");
        }
        std::copy(zip_marker.begin(), zip_marker.end(), bytes.begin());
    }
    publish_training_file(path, [&](std::ostream& stream) {
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    });
}

void export_gpt_weights(const fs::path& path, torch::jit::Module& module, const IValue& config,
                        const std::string& info) {
    const core::Stopwatch timer;
    const torch::NoGradGuard guard;
    auto weights = make_dict();
    for (const auto& parameter : module.named_parameters()) {
        put(weights, parameter.name, parameter.value.detach().to(torch::kCPU).to(torch::kFloat16));
    }
    auto root = make_dict();
    put(root, "weight", IValue(weights));
    put(root, "config", config);
    put(root, "info", IValue(info));
    write_training_pickle(path, IValue(root));
    gsv::log::info("已保存半精度推理 ckpt {}（{}，{} 个参数 key，info={}，{:.2f}s）",
                   gsv::utf8::to_utf8(path.filename()), megabytes_text(path), weights.size(), info,
                   timer.elapsed());
}

void export_sovits_lora(const fs::path& path, std::span<const WeightTensor> parameters,
                       const IValue& config, const S2FinetuneOptions& options, int epoch,
                       std::int64_t step) {
    const torch::NoGradGuard guard;
    auto weights = make_dict();
    for (const auto& parameter : parameters) {
        put(weights, parameter.name, parameter.tensor.detach().to(torch::kCPU, torch::kFloat16));
    }
    auto root = make_dict();
    put(root, "weight", IValue(weights));
    put(root, "config", config);
    put(root, "info", std::to_string(epoch) + "epoch_" + std::to_string(step) + "iteration");
    put(root, "lora_rank", static_cast<std::int64_t>(options.lora_rank));
    write_training_pickle(path, IValue(root), options.lora_version == "v5dev" ? "07" : "08");
    gsv::log::plain("已导出 V5 S2 LoRA：{}（rank={}，{}）",
                    gsv::utf8::to_utf8(path), options.lora_rank, megabytes_text(path));
}

void export_sovits_weights(const fs::path& path, torch::jit::Module& module, const IValue& config,
                       int epoch, std::int64_t step) {
    const torch::NoGradGuard guard;
    auto weights = make_dict();
    for (const auto& parameter : module.named_parameters()) {
        put(weights, parameter.name, parameter.value.detach().to(torch::kCPU, torch::kFloat16));
    }
    for (const auto& buffer : module.named_buffers()) {
        auto value = buffer.value.detach().cpu();
        if (value.is_floating_point()) value = value.to(torch::kFloat16);
        put(weights, buffer.name, std::move(value));
    }
    auto root = make_dict();
    put(root, "weight", IValue(weights));
    put(root, "config", config);
    put(root, "info", std::to_string(epoch) + "epoch_" + std::to_string(step) + "iteration");
    write_training_pickle(path, IValue(root));
}

}
}
