module;
#include <torch/torch.h>
#include <torch/types.h>
#include <ATen/Functions.h>
#include <cmath>

module voc.models.demucs.common.wave_demucs;
import std;

extern "C++" {
namespace rvc::models {

WaveDemucs::WaveDemucs(const Weights& weights, const io::Value* kwargs, bool packaged, bool unit_model) {
    const auto option = [&](const char* key, int64_t fallback) {
        const auto* value = kwargs ? kwargs->find(key) : nullptr;
        return value && !value->is_null() ? value->as_int() : fallback;
    };
    const auto conv = [&](const std::string& prefix) {
        return Conv{weights.at(prefix + ".weight"), weights.at(prefix + ".bias")};
    };
    size_t depth = 0;
    while (weights.contains(std::format("encoder.{}.0.weight", depth))) ++depth;
    if (!depth || depth > 16) throw std::invalid_argument("Demucs 编码层数无效");
    const bool rewrite = weights.contains("encoder.0.2.weight");
    for (size_t i = 0; i < depth; ++i) {
        const auto enc = std::format("encoder.{}.", i);
        const auto dec = std::format("decoder.{}.", depth - i - 1);
        Stage stage{conv(enc + "0"), conv(dec + (rewrite ? "2" : "0"))};
        if (rewrite) {
            stage.encode_rewrite = conv(enc + "2");
            stage.decode_rewrite = conv(dec + "0");
        }
        stages_.push_back(std::move(stage));
    }
    const auto& first = stages_.front();
    kernel_ = first.down.weight.size(2);
    stride_ = option("stride", 4);
    context_ = option("context", rewrite ? first.decode_rewrite.weight.size(2) : 3);
    normalize_ = option("normalize", false) != 0;
    glu_ = rewrite && first.encode_rewrite.weight.size(0) == 2 * first.down.weight.size(0);
    const bool inferred = rewrite && stages_.back().up.weight.size(1) == stages_.back().down.weight.size(0);
    resample_ = option("upsample", option("resample", packaged || unit_model || inferred)) != 0;
    if (first.down.weight.size(1) != 2 || stride_ < 1 || stride_ > kernel_ || context_ < 1 || context_ > 64)
        throw std::invalid_argument("Demucs 双声道权重或卷积配置无效");
    const auto n = first.up.bias.numel() / 2;
    if (const auto* names = kwargs ? kwargs->find("sources") : nullptr; names && names->is_sequence()) {
        for (const auto& name : names->as_sequence()) stems.push_back(name.as_string());
    } else if (n == 4) stems = {"drums","bass","other","vocals"};
    else if (n == 2) stems = {"vocals","non_vocals"};
    else for (int64_t i = 0; i < n; ++i) stems.push_back(std::format("source_{}", i));
    if (stems.empty() || first.up.bias.numel() != static_cast<int64_t>(2 * stems.size()))
        throw std::invalid_argument("Demucs 音轨数与输出通道不一致");
    std::set<std::string> unique_names;
    for (const auto& name : stems) {
        if (name.empty() || name=="." || name==".." || name.find_first_of("/\\<>:\"|?*")!=name.npos ||
            std::ranges::any_of(name, [](unsigned char c) { return c<32; }) || !unique_names.insert(name).second)
            throw std::invalid_argument("Demucs 音轨名称无效或重复");
    }
    for (int i = 0; weights.contains(std::format("lstm.lstm.weight_ih_l{}", i)); ++i) {
        for (const char* suffix : {"", "_reverse"}) {
            for (const char* param : {"weight_ih","weight_hh","bias_ih","bias_hh"})
                recurrent_.push_back(weights.at(std::format("lstm.lstm.{}_l{}{}", param,i,suffix)));
        }
    }
    if (!recurrent_.empty()) projection_ = conv("lstm.linear");
}

int64_t WaveDemucs::valid_length(int64_t frames) const {
    if (resample_) frames *= 2;
    for (size_t i = 0; i < stages_.size(); ++i) {
        frames = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(double(frames - kernel_) / stride_)) + 1);
        frames += context_ - 1;
    }
    for (size_t i = 0; i < stages_.size(); ++i) frames = (frames - 1) * stride_ + kernel_;
    return resample_ ? (frames + 1) / 2 : frames;
}

torch::Tensor WaveDemucs::forward(const torch::Tensor& stereo, std::stop_token stop) const {
    const int64_t length = stereo.size(1);
    auto x = stereo.unsqueeze(0);
    torch::Tensor mean, deviation;
    if (normalize_) {
        const auto mono = x.mean(1, true);
        mean = mono.mean(-1, true);
        deviation = mono.std(-1, true, true);
        x = (x - mean) / (1e-5 + deviation);
    } else x = x / 1.00001;
    if (resample_) x = at::upsample_linear1d(x, {2 * length}, false);
    const auto conv = [](const torch::Tensor& in, const Conv& w, int64_t stride, bool transposed = false) {
        return transposed ? at::conv_transpose1d(in,w.weight,w.bias,stride) :
                            at::conv1d(in,w.weight,w.bias,stride);
    };
    const auto activate = [&](const torch::Tensor& in) { return glu_ ? at::glu(in, 1) : in.relu(); };
    std::vector<torch::Tensor> skip;
    for (const auto& stage : stages_) {
        if (stop.stop_requested()) return {};
        x = conv(x, stage.down, stride_).relu();
        if (stage.encode_rewrite.weight.defined()) x = activate(conv(x, stage.encode_rewrite, 1));
        skip.push_back(x);
    }
    if (!recurrent_.empty()) {
        const auto layers = static_cast<int64_t>(recurrent_.size() / 8);
        const auto h = torch::zeros({layers * 2, x.size(0), x.size(1)}, x.options());
        x = std::get<0>(at::lstm(x.permute({2,0,1}), {h,h}, recurrent_, true, layers, 0, false, true, false));
        x = at::linear(x, projection_.weight, projection_.bias).permute({1,2,0});
    }
    for (size_t i = stages_.size(); i-- > 0;) {
        if (stop.stop_requested()) return {};
        const auto& stage = stages_[i];
        x = x + skip[i].narrow(-1, (skip[i].size(-1) - x.size(-1)) / 2, x.size(-1));
        if (stage.decode_rewrite.weight.defined()) x = activate(conv(x, stage.decode_rewrite, 1));
        x = conv(x, stage.up, stride_, true);
        if (i) x = x.relu();
    }
    if (resample_) x = at::upsample_linear1d(x, {length}, false);
    if (normalize_) x = x * deviation + mean;
    return x.reshape({static_cast<int64_t>(stems.size()),2,-1});
}
V3Demucs::V3Demucs(const Weights& weights, const io::Value& cfg) : DemucsLayers(weights) {
    const auto integer=[&](const char* name, int64_t fallback) {
        auto* value=cfg.find(name);
        return value ? value->as_int() : fallback;
    };
    const auto flag=[&](const char* name, bool fallback) {
        auto* value=cfg.find(name);
        return value ? value->as_bool() : fallback;
    };
    depth_=integer("depth",6); kernel_=integer("kernel_size",8); stride_=integer("stride",4);
    groups_=integer("norm_groups",4); resample_=flag("resample",true); normalize_=flag("normalize",true);
    gelu_=flag("gelu",true); glu_=flag("glu",true);
    if (depth_<1 || depth_>16 || kernel_<1 || stride_<1 || groups_<1 ||
        integer("lstm_layers",0)!=0 || integer("audio_channels",2)!=2)
        throw std::invalid_argument("Unsupported v3 Demucs architecture");
}

int64_t V3Demucs::valid_length(int64_t length) const {
    if (resample_) length*=2;
    for (int64_t i=0;i<depth_;++i) length=std::max<int64_t>(1,1+static_cast<int64_t>(std::ceil(double(length-kernel_)/stride_)));
    for (int64_t i=0;i<depth_;++i) length=(length-1)*stride_+kernel_;
    return resample_ ? (length+1)/2 : length;
}

torch::Tensor V3Demucs::forward(const Tensor& stereo, std::stop_token stop) const {
    const auto length=stereo.size(-1);
    auto x=stereo.unsqueeze(0);
    Tensor mean,deviation;
    if (normalize_) {
        auto mono=x.mean(1,true);
        mean=mono.mean(-1,true); deviation=mono.std(-1,true,true);
        x=(x-mean)/(deviation+1e-5);
    }
    const auto padded=valid_length(length), delta=padded-length;
    if (delta) x=at::constant_pad_nd(x,{delta/2,delta-delta/2});
    if (resample_) x=at::upsample_linear1d(x,{padded*2},false);
    auto activate=[&](const Tensor& y){return gelu_ ? at::gelu(y) : at::relu(y);};
    auto gate=[&](const Tensor& y){return glu_ ? at::glu(y,1) : at::relu(y);};
    std::vector<Tensor> skips;
    for (int64_t i=0;i<depth_;++i) {
        if (stop.stop_requested()) return {};
        const auto prefix="encoder."+std::to_string(i)+".";
        x=activate(group(convolution(x,prefix+"0",stride_,0),prefix+"1",groups_));
        const bool has_dconv=weights_.contains(prefix+"3.layers.0.0.weight");
        if (has_dconv) x=dconv(x,prefix+"3");
        const int rewrite=has_dconv ? 4 : 3;
        if (weights_.contains(prefix+std::to_string(rewrite)+".weight"))
            x=gate(group(convolution(x,prefix+std::to_string(rewrite),1,0),prefix+std::to_string(rewrite+1),groups_));
        skips.push_back(x);
    }
    for (int64_t i=0;i<depth_;++i) {
        if (stop.stop_requested()) return {};
        const auto prefix="decoder."+std::to_string(i)+".";
        const auto& skip=skips[depth_-1-i];
        x=x+skip.narrow(-1,(skip.size(-1)-x.size(-1))/2,x.size(-1));
        int block=0;
        const bool rewrite=weights_.contains(prefix+"3.weight") || weights_.contains(prefix+"3.layers.0.0.weight");
        if (rewrite) {
            const auto pad=weights_.at(prefix+"0.weight").size(2)/2;
            x=gate(group(convolution(x,prefix+"0",1,pad),prefix+"1",groups_));
            block=3;
        }
        if (weights_.contains(prefix+std::to_string(block)+".layers.0.0.weight"))
            x=dconv(x,prefix+std::to_string(block++));
        x=convolution(x,prefix+std::to_string(block),stride_,0,true);
        if (i+1<depth_) x=activate(group(x,prefix+std::to_string(block+1),groups_));
    }
    if (resample_) x=at::upsample_linear1d(x,{padded},false);
    if (normalize_) x=x*deviation+mean;
    return x.narrow(-1,(x.size(-1)-length)/2,length).reshape({-1,2,length});
}
} // namespace rvc::models
} // extern "C++"
