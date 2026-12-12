module;
#include <torch/types.h>
#include <ATen/Functions.h>
#include <cmath>

module voc.models.scnet.scnet;
import std;

extern "C++" {
namespace rvc::models {
using torch::Tensor;
ScNet::ScNet(const Weights& weights, std::array<double,3> fractions, std::array<int64_t,3> strides,
             int64_t fft, int64_t hop, int64_t win, bool normalized, int64_t channels)
    : weights_(weights), fractions_(fractions), strides_(strides), fft_(fft), hop_(hop), win_(win),
      channels_(channels), normalized_(normalized) {
    double sum = 0;
    for (size_t b=0; b<3; ++b) {
        if (!(fractions[b]>0 && fractions[b]<1) || strides[b]<1 || strides[b]>fft)
            throw std::invalid_argument("SCNet 频带或步长无效");
        sum += fractions[b];
    }
    if (std::abs(sum-1)>1e-5) throw std::invalid_argument("SCNet 频带比例之和必须为 1");
    while (weights.contains(std::format("encoder.{}.globalconv.weight",levels_))) ++levels_;
    while (weights.contains(std::format("separation_net.dp_modules.{}.norm_layers.0.weight",blocks_))) ++blocks_;
    if (!levels_ || !blocks_ || blocks_%2 || weights.at("encoder.0.SDlayer.convs.0.weight").size(1)!=2*channels)
        throw std::invalid_argument("SCNet 编码器或双路径权重与配置不匹配");
    const auto width = weights.at(std::format("decoder.{}.1.convtrs.0.bias",levels_-1)).numel();
    sources_ = width/(2*channels);
    if (!sources_ || sources_*2*channels!=width) throw std::invalid_argument("SCNet 音轨通道无效");
}

Tensor ScNet::norm(const Tensor& x, const std::string& name) const {
    return at::group_norm(x, 1, weights_.at(name+".weight"), weights_.at(name+".bias"));
}
Tensor ScNet::conv2(const Tensor& x,const std::string& name,int64_t stride,int64_t pad,bool transpose) const {
    const auto& weight = weights_.at(name+".weight");
    const auto& bias = weights_.at(name+".bias");
    if (transpose) return at::conv_transpose2d(x, weight, bias, {stride,1}, {pad,pad});
    return at::conv2d(x, weight, bias, {stride,1}, {pad,pad});
}
Tensor ScNet::band_residual(Tensor x,const std::string& prefix) const {
    const auto conv = [&](const Tensor& in,const std::string& key,int64_t groups=1) {
        const auto& weight = weights_.at(key+".weight");
        return at::conv1d(in, weight, weights_.at(key+".bias"), {1}, {weight.size(2)/2}, {1}, groups);
    };
    for (int i=0;;++i) {
        const auto name = std::format("{}.layers.{}.",prefix,i);
        if (!weights_.contains(name+"0.weight")) break;
        auto y = at::glu(conv(norm(x,name+"0"),name+"1"),1);
        y = norm(conv(y,name+"3",y.size(1)),name+"4");
        x = x + conv(y*y.sigmoid(),name+"6");
    }
    return x;
}

Tensor ScNet::dual_path(Tensor x,const std::string& prefix) const {
    const auto b=x.size(0), c=x.size(1), f=x.size(2), t=x.size(3);
    for (int axis=0; axis<2; ++axis) {
        const auto lstm = std::format("{}.lstm_layers.{}.",prefix,axis);
        std::vector<Tensor> params;
        for (const auto* suffix : {"","_reverse"})
            for (const auto* param : {"weight_ih_l0","weight_hh_l0","bias_ih_l0","bias_hh_l0"})
                params.push_back(weights_.at(lstm+param+suffix));
        auto y = norm(x,std::format("{}.norm_layers.{}",prefix,axis));
        y = axis==0 ? y.transpose(1,3).contiguous().view({b*t,f,c})
                    : y.transpose(1,2).contiguous().view({b*f,c,t}).transpose(1,2);
        const auto zero = torch::zeros({2,y.size(0),params[1].size(1)},y.options());
        y = std::get<0>(at::lstm(y,{zero,zero},params,true,1,0,false,true,true));
        const auto fc = std::format("{}.linear_layers.{}.",prefix,axis);
        y = at::linear(y,weights_.at(fc+"weight"),weights_.at(fc+"bias"));
        x = (axis==0 ? y.view({b,t,f,c}).transpose(1,3)
                     : y.transpose(1,2).contiguous().view({b,f,c,t}).transpose(1,2)) + x;
    }
    return x;
}

Tensor ScNet::forward(const Tensor& input) const {
    const auto samples=input.size(2), batch=input.size(0);
    auto pad=hop_-samples%hop_;
    if ((samples+pad)/hop_%2==0) pad+=hop_;
    auto x=at::constant_pad_nd(input,{0,pad}).flatten(0,1);
    x=at::view_as_real(at::stft(x,fft_,hop_,win_,{},true,"reflect",normalized_,true,true));
    const auto bins=x.size(1), frames=x.size(2);
    x=x.permute({0,3,1,2}).reshape({batch,2*channels_,bins,frames});
    struct EncoderState {Tensor skip; std::array<int64_t,3> original, compressed;};
    std::vector<EncoderState> history;
    for (int level=0;level<levels_;++level) {
        const auto prefix=std::format("encoder.{}.",level);
        const auto freq=x.size(2);
        const std::array<int64_t,4> edge{0,static_cast<int64_t>(std::ceil(freq*fractions_[0])),
            static_cast<int64_t>(std::ceil(freq*(fractions_[0]+fractions_[1]))),freq};
        EncoderState state;
        std::vector<Tensor> bands;
        for (size_t b=0;b<3;++b) {
            const auto length=state.original[b]=edge[b+1]-edge[b], stride=strides_[b];
            if (length<=0) throw std::invalid_argument("SCNet 频带为空");
            const auto down=std::format("{}SDlayer.convs.{}",prefix,b);
            const auto padding=stride==1 ? weights_.at(down+".weight").size(2)-1 : (stride-length%stride)%stride;
            auto band=at::constant_pad_nd(x.narrow(2,edge[b],length),{0,0,padding/2,padding-padding/2});
            band=conv2(band,down,stride,0);
            const auto width=state.compressed[b]=band.size(2), channels=band.size(1);
            band=band.transpose(1,2).reshape({batch*width,channels,frames});
            band=band_residual(band,std::format("{}conv_modules.{}",prefix,b));
            bands.push_back(at::gelu(band.view({batch,width,channels,frames}).transpose(1,2)));
        }
        state.skip=at::cat(bands,2);
        x=conv2(state.skip,prefix+"globalconv",1,1);
        history.push_back(std::move(state));
    }
    for (int i=0;i<blocks_;++i) {
        x=dual_path(x,std::format("separation_net.dp_modules.{}",i)).to(at::kFloat);
        if (i%2==0) {
            const auto frequency=at::fft_rfft(x,{},3,"ortho");
            x=at::cat({at::real(frequency),at::imag(frequency)},1);
        } else {
            const auto halves=x.chunk(2,1);
            x=at::fft_irfft(at::complex(halves[0],halves[1]),{},3,"ortho");
        }
    }
    for (int level=0;level<levels_;++level) {
        const auto prefix=std::format("decoder.{}.",level);
        const auto& state=history[levels_-level-1];
        x=at::glu(conv2((x+state.skip).repeat({1,2,1,1}),prefix+"0.conv",1,1),1);
        std::vector<Tensor> bands;
        int64_t offset=0;
        for (size_t b=0;b<3;++b) {
            auto band=conv2(x.narrow(2,offset,state.compressed[b]),std::format("{}1.convtrs.{}",prefix,b),strides_[b],0,true);
            bands.push_back(band.narrow(2,(band.size(2)-state.original[b])/2,state.original[b]));
            offset+=state.compressed[b];
        }
        x=at::cat(bands,2);
    }
    x=x.reshape({batch,2*channels_,sources_,bins,frames}).reshape({-1,2,bins,frames}).permute({0,2,3,1}).contiguous();
    x=at::istft(at::view_as_complex(x),fft_,hop_,win_,{},true,normalized_,true);
    return x.reshape({batch,sources_,channels_,-1}).narrow(3,0,samples).to(input.scalar_type());
}
}
} // extern "C++"
