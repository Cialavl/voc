module;
#include <torch/types.h>
#include <ATen/Functions.h>

module voc.models.apollo.apollo;
import std;

extern "C++" {
namespace rvc::models {
using torch::Tensor;
Apollo::Apollo(const Weights& weights, int64_t fft) : weights_(weights), fft_(fft) {
    for (int b=0;;++b) {
        const auto name=std::format("BN.{}.0.weight",b);
        if (!weights.contains(name)) break;
        const auto width=(weights.at(name).numel()-1)/2;
        if (width<1 || weights.at(std::format("output.{}.1.weight",b)).size(0)!=width*4)
            throw std::invalid_argument("Apollo 输入与输出频带不匹配");
        bands_.push_back(width);
    }
    while (weights.contains(std::format("net.{}.band_net.cos_freq",layers_))) ++layers_;
    if (!layers_ || std::accumulate(bands_.begin(),bands_.end(),int64_t{})!=fft_/2+1)
        throw std::invalid_argument("Apollo 频带宽度与 FFT 配置不匹配");
    window_=torch::hann_window(fft_,torch::kFloat32).to(weights.at("BN.0.0.weight").device());
    while (prefix_count_ < static_cast<int64_t>(bands_.size()) && bands_[prefix_count_] == bands_.front())
        ++prefix_count_;
    const auto pack = [&](const char* section) {
        std::vector<Tensor> norm, weight, bias;
        for (int64_t i=0; i<prefix_count_; ++i) {
            const auto p=std::format("{}.{}.",section,i);
            norm.push_back(weights.at(p+"0.weight"));
            weight.push_back(weights.at(p+"1.weight"));
            bias.push_back(weights.at(p+"1.bias"));
        }
        return PackedProjection{at::stack(norm),at::cat(weight),at::cat(bias)};
    };
    input_prefix_=pack("BN");
    output_prefix_=pack("output");
}

Tensor Apollo::PackedProjection::apply(const Tensor& input) const {
    const auto bands=input.size(1), features=input.size(2);
    const auto values=input.to(at::kFloat);
    const auto normalized=(values*at::rsqrt(values.square().mean(2,true)+1e-5)).to(input.scalar_type());
    auto scaled=normalized*norm.reshape({1,bands,features,1});
    return at::conv1d(scaled.flatten(1,2),weight,bias,1,0,1,bands)
        .reshape({input.size(0),bands,-1,input.size(3)});
}

Tensor Apollo::normalize(const Tensor& x,const std::string& prefix) const {
    const auto& weight=weights_.at(prefix+".weight");
    if (x.is_cuda() && (x.scalar_type()==at::kHalf || x.scalar_type()==at::kBFloat16))
        return at::rms_norm(x.transpose(1,2),{x.size(1)},weight.to(x.scalar_type()),1e-5).transpose(1,2);
    return at::rms_norm(x.transpose(1,2),{x.size(1)},{},1e-5).transpose(1,2).to(x.scalar_type())*
        weight.reshape({1,-1,1});
}
Tensor Apollo::pointwise(const Tensor& x,const std::string& prefix) const {
    const auto bias=weights_.find(prefix+".bias");
    return at::linear(x.transpose(1,2),weights_.at(prefix+".weight").squeeze(2),
                      bias==weights_.end()?Tensor{}:bias->second).transpose(1,2);
}
Tensor Apollo::band_attention(const Tensor& x,const std::string& prefix) const {
    const auto channels=x.size(1), bands=x.size(2), batch=x.size(0);
    const auto& cos=weights_.at(prefix+".cos_freq").narrow(0,0,bands);
    const auto& sin=weights_.at(prefix+".sin_freq").narrow(0,0,bands);
    const auto dimension=cos.size(1), heads=channels/dimension;
    auto qkv=pointwise(normalize(x,prefix+".input_norm"),prefix+".weight")
        .reshape({batch,heads,dimension*3,bands}).transpose(2,3).chunk(3,-1);
    const auto rotate=[&](const Tensor& values) {
        if (values.is_cuda() && (values.scalar_type()==at::kHalf || values.scalar_type()==at::kBFloat16)) {
            const auto even=values.slice(-1,0,dimension,2), odd=values.slice(-1,1,dimension,2);
            const auto c=cos.to(values.scalar_type()).slice(-1,0,dimension,2);
            const auto s=sin.to(values.scalar_type()).slice(-1,0,dimension,2);
            return at::stack({even*c-odd*s,odd*c+even*s},-1).flatten(-2).contiguous();
        }
        const auto pairs=values.unflatten(-1,{-1,2});
        const auto rotated=at::stack({-pairs.select(-1,1),pairs.select(-1,0)},-1).flatten(-2);
        return (values*cos+rotated*sin).contiguous();
    };
    auto y=at::scaled_dot_product_attention(rotate(qkv[0]),rotate(qkv[1]),qkv[2],{},0,false);
    y=pointwise(y.transpose(2,3).reshape({batch,channels,bands}),prefix+".output")+x;
    const auto parts=at::silu(pointwise(normalize(y,prefix+".MLP.0"),prefix+".MLP.1")).chunk(2,1);
    return y+pointwise(at::silu(parts[0])*parts[1],prefix+".MLP_output");
}
Tensor Apollo::temporal_conv(Tensor x,const std::string& prefix) const {
    for (int i=0;;++i) {
        const auto p=std::format("{}.blocks.{}.conv.",prefix,i);
        const auto found=weights_.find(p+"0.weight");
        if (found==weights_.end()) break;
        const auto& weight=found->second;
        auto y=at::conv1d(x,weight,weights_.at(p+"0.bias"),1,(weight.size(2)-1)/2,1,x.size(1));
        y=at::silu(pointwise(normalize(y,p+"1"),p+"2"));
        x=x+pointwise(y,p+"4");
    }
    return x;
}
Tensor Apollo::forward(const Tensor& wave) const {
    const auto batch=wave.size(0), channels=wave.size(1), samples=wave.size(2);
    const auto spec=at::stft(wave.flatten(0,1),fft_,fft_/2,fft_,window_,true,"reflect",false,true,true);
    const auto width=bands_.front(), prefix_bins=prefix_count_*width;
    const auto packed=spec.narrow(1,0,prefix_bins).unflatten(1,{prefix_count_,width});
    const auto power=(packed.abs().square().sum(2)+std::numeric_limits<float>::epsilon()).sqrt().unsqueeze(2);
    const auto norm=at::complex(at::real(packed)/power,at::imag(packed)/power);
    std::vector<Tensor> features;
    features.push_back(input_prefix_.apply(at::cat({at::real(norm),at::imag(norm),power.log()},2)));
    int64_t offset=prefix_bins;
    for (size_t i=prefix_count_;i<bands_.size();++i) {
        const auto slice=spec.narrow(1,offset,bands_[i]);
        const auto power=(slice.abs().square().sum(1,true)+std::numeric_limits<float>::epsilon()).sqrt();
        auto x=at::cat({at::real(slice)/power,at::imag(slice)/power,power.log()},1);
        const auto prefix=std::format("BN.{}.",i);
        features.push_back(at::conv1d(normalize(x,prefix+"0"),weights_.at(prefix+"1.weight"),
                                      weights_.at(prefix+"1.bias")).unsqueeze(1));
        offset+=bands_[i];
    }
    auto x=features.size()==1 ? features.front() : at::cat(features,1);
    const auto frames=x.size(3), dimension=x.size(2), bands=x.size(1), rows=batch*channels;
    for (int i=0;i<layers_;++i) {
        const auto prefix=std::format("net.{}.",i);
        auto band=x.permute({0,3,2,1}).reshape({rows*frames,dimension,bands});
        band=band_attention(band,prefix+"band_net").reshape({rows,frames,dimension,bands}).permute({0,3,2,1});
        x=temporal_conv(band.reshape({rows*bands,dimension,frames}),prefix+"seq_net")
            .reshape({rows,bands,dimension,frames});
    }
    std::vector<Tensor> estimates;
    const auto parts=output_prefix_.apply(x.narrow(1,0,prefix_count_)).chunk(2,2);
    const auto ri=(parts[0]*parts[1].sigmoid()).reshape({rows,prefix_count_,2,width,frames}).to(at::kFloat);
    estimates.push_back(at::complex(ri.select(2,0),ri.select(2,1)).flatten(1,2));
    for (size_t i=prefix_count_;i<bands_.size();++i) {
        const auto prefix=std::format("output.{}.",i);
        auto ri=at::glu(at::conv1d(normalize(x.select(1,i),prefix+"0"),weights_.at(prefix+"1.weight"),
                                  weights_.at(prefix+"1.bias")),1).reshape({rows,2,bands_[i],frames}).to(at::kFloat);
        estimates.push_back(at::complex(ri.select(1,0),ri.select(1,1)));
    }
    auto y=at::istft(at::cat(estimates,1),fft_,fft_/2,fft_,window_,true,false,true,samples);
    return y.reshape({batch,1,channels,samples});
}
}
} // extern "C++"
