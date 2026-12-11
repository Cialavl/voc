#include <torch/script.h>
#include <torch/torch.h>

import std;
import gsv.model.api;
import rvc.io;
import gsv.utf8.paths;

namespace gsv::model {
namespace fs = std::filesystem;

EncoderWeights::EncoderWeights(const fs::path& source) {
    if (source.empty()) return;
    const auto path = fs::is_directory(source) ? source / "pytorch_model.bin" : source;
    auto loaded = rvc::io::load_checkpoint_value(path);
    if (!loaded) throw std::runtime_error("加载编码器权重失败: " + loaded.error());
    if (!loaded->is_dict()) throw std::runtime_error("编码器权重需要张量字典");
    for (const auto& [key,value] : loaded->as_dict()) {
        if (key.is_string() && value.is_tensor()) tensors_.emplace(key.as_string(),value.as_tensor());
    }
    if (tensors_.empty()) throw std::runtime_error("编码器权重没有张量: " + utf8::to_utf8(path));
}

void EncoderWeights::apply(ScriptModule& graph, std::string_view prefix) const {
    if (tensors_.empty()) return;
    const torch::NoGradGuard guard;
    const auto copy = [&](std::string_view name, const torch::Tensor& dest, bool buffer) {
        if (!name.starts_with(prefix)) throw std::runtime_error("编码器图的参数名称不匹配: " + std::string(name));
        std::string key(name.substr(prefix.size()));
        auto it = tensors_.find(key);
        if (it == tensors_.end()) {
            constexpr std::string_view gain = ".parametrizations.weight.original0", vector = ".parametrizations.weight.original1";
            if (key.ends_with(gain)) key.replace(key.size()-gain.size(),gain.size(),".weight_g");
            else if (key.ends_with(vector)) key.replace(key.size()-vector.size(),vector.size(),".weight_v");
            it = tensors_.find(key);
        }
        if (it == tensors_.end()) {
            if (buffer && (key.ends_with("position_ids") || key.ends_with("token_type_ids"))) return;
            throw std::runtime_error("编码器权重缺少 " + key);
        }
        if (!it->second.sizes().equals(dest.sizes())) throw std::runtime_error("编码器参数形状不匹配: " + key);
        dest.copy_(it->second);
    };
    for (const auto& p : graph.module().named_parameters()) copy(p.name,p.value,false);
    for (const auto& b : graph.module().named_buffers()) copy(b.name,b.value,true);
}

}
