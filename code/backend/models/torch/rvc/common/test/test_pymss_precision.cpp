#include <torch/torch.h>

#include <torch/types.h>

// Run the same network projections with CUDA FP16 as an independent numerical reference.

import std;
import rvc.core;
import rvc.core.api;
import rvc.models.dml;
import rvc.testing;

class CudaReference final : public rvc::models::RoformerKernels {
    static torch::Tensor half(const torch::Tensor& t) { return t.to(torch::kCUDA,torch::kHalf); }
public:
    void set_architecture(bool, std::optional<bool>) override {}
    bool retry_float32(const std::exception&) override { return false; }
    torch::Tensor linear(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& bias) override {
        auto y = torch::matmul(half(x),half(w).transpose(0,1));
        if (bias.defined()) y = y + half(bias);
        return y.to(torch::kCPU,torch::kFloat);
    }
    torch::Tensor attention(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, double scale) override {
        auto scores = torch::matmul(half(q),half(k).transpose(-1,-2)).to(torch::kFloat);
        auto probs = (scores * scale).softmax(-1).to(torch::kHalf);
        return torch::matmul(probs,half(v)).to(torch::kCPU,torch::kFloat);
    }
};
int main(int argc,char** argv) try {
    if (argc != 5) throw std::invalid_argument("usage: rvc_test_pymss_precision weights yaml stereo44100.wav dml:N");
    torch::InferenceMode guard;
    auto wave = rvc::core::load_audio_channels(rvc::core::utf8_path(argv[3]));
    if (!wave || wave->sample_rate != 44100 || wave->samples.size(0) != 2) throw std::invalid_argument("expected stereo 44100 Hz");
    std::vector<rvc::models::RoformerStem> reference, outputs;
    for (int i=0;i<2;++i) {
        rvc::models::RoformerOptions options;
        if (i) rvc::models::roformer_device(argv[4],options);
        else options.kernels = std::make_shared<CudaReference>();
        rvc::models::Roformer engine(rvc::core::utf8_path(argv[1]), rvc::core::utf8_path(argv[2]),torch::kCPU,options);
        (i ? outputs : reference) = engine.separate(wave->samples);
    }
    if (outputs.size()!=reference.size() || outputs.empty()) return 1;
    for(size_t i=0;i<outputs.size();++i) {
        const auto& ref=reference[i].audio;
        if(outputs[i].name!=reference[i].name || outputs[i].audio.sizes()!=ref.sizes()) return 1;
        auto error=outputs[i].audio-ref;
        auto peak=error.abs().amax().item<double>();
        auto noise=error.square().sum().item<double>();
        auto power=ref.square().sum().item<double>(), mix=wave->samples.square().sum().item<double>();
        auto snr=10*std::log10(power/noise), relative=10*std::log10(mix/noise);
        std::println("{} frames={} peak={:.7f} stem_snr_dB={:.2f} input_relative_dB={:.2f}",outputs[i].name,ref.size(1),peak,snr,relative);
        if (!(peak < 0.003 && relative >= 40)) return 1;
    }
    return 0;
} catch(const std::exception& e){std::println(stderr,"{}",e.what());return 1;}
