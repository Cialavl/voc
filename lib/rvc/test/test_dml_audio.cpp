#include "rvc/core/torchgate.hpp"
#include "rvc/io/checkpoint_writer.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/dml/roformer.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <print>

namespace {
using torch::Tensor;

Tensor reference_gate(const Tensor& x, const Tensor& noise, const rvc::core::TorchGate::Options& o,
                      const Tensor& filter) {
    auto window = torch::hann_window(o.n_fft);
    auto stft = [&](const Tensor& y) { return y.stft(o.n_fft, o.n_fft/4, o.n_fft, window,
        true, "reflect", false, true, true); };
    auto db = [](const Tensor& z) {
        auto level = 20 * (z.abs() + std::numeric_limits<double>::epsilon()).log10();
        return torch::maximum(level, std::get<0>(level.max(-1, true)) - 40);
    };
    auto spec = stft(x);
    Tensor mask;
    if (o.nonstationary) {
        auto amp = spec.abs();
        auto k = torch::ones({1,1,o.n_movemean_nonstationary});
        auto avg = torch::nn::functional::conv1d(amp.reshape({-1,1,amp.size(-1)}), k,
            torch::nn::functional::Conv1dFuncOptions().padding(torch::kSame)).reshape_as(amp) / o.n_movemean_nonstationary;
        mask = (((amp-avg)/(avg+1e-6)-o.n_thresh_nonstationary)/o.temp_coeff_nonstationary).sigmoid();
    } else {
        auto [stddev, mean] = at::std_mean(db(stft(noise)), at::IntArrayRef{-1}, true, true);
        mask = (db(spec) > mean + o.n_std_thresh_stationary * stddev).to(torch::kFloat);
    }
    mask = 1 + o.prop_decrease * (mask - 1);
    if (filter.defined()) mask = torch::nn::functional::conv2d(mask.unsqueeze(1),filter,
        torch::nn::functional::Conv2dFuncOptions().padding(torch::kSame)).squeeze(1);
    return (spec * mask).istft(o.n_fft, o.n_fft/4, o.n_fft, window, true, false, true);
}
}
int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--overflow-fixture") {
        auto root = rvc::io::load_checkpoint_value(rvc::core::utf8_path(argv[2]));
        if (!root) throw std::runtime_error(root.error());
        const auto* state = root->find("state_dict");
        if (!state) state = &*root;
        const auto* bias = state->find("band_split.to_features.0.1.bias");
        if (!bias || !bias->is_tensor()) throw std::runtime_error("fixture missing first band bias");
        bias->as_tensor().fill_(70000);
        auto saved = rvc::io::save_value_checkpoint(rvc::core::utf8_path(argv[3]), *root);
        if (!saved) throw std::runtime_error(saved.error());
        return 0;
    }
    if (argc != 2) throw std::invalid_argument("usage: rvc_test_dml_audio dml:N");
    const auto device = rvc::models::dml::parse_adapter(argv[1]);
    if (!device) throw std::invalid_argument("expected dml:N");
    rvc::models::dml::DmlOptions opts;
    opts.adapter_index = *device;
    auto backend = rvc::models::dml::DmlBackend::load_compute(opts);
    if (!backend) throw std::runtime_error(backend.error());
    torch::InferenceMode guard;
    torch::manual_seed(41);
    for (int rate : {16000, 48000}) for (bool nonstationary : {false,true}) {
        rvc::core::TorchGate::Options o;
        o.n_fft = rate / 100 * 4;
        o.prop_decrease = 0.9;
        o.nonstationary = nonstationary;
        rvc::core::TorchGate gate(rate, o);
        gate.enable_directml(**backend);
        auto time = torch::arange(rate/4+37, torch::kFloat) / rate;
        auto x = torch::sin(time*1521.57).unsqueeze(0)*0.2 + torch::randn({2,time.size(0)})*0.025;
        auto noise = torch::randn({2,rate/3})*0.025;
        for (bool external : {false,true}) {
            auto expected = reference_gate(x, external ? noise : x, o, gate.smoothing_filter());
            auto output = gate.forward(x, external ? std::optional<Tensor>(noise) : std::nullopt);
            auto delta = expected-output;
            auto peak = delta.abs().max().item<float>();
            auto snr = 10*std::log10(expected.square().sum().item<double>() / delta.square().sum().item<double>());
            std::println("TorchGate {} Hz nonstationary={} external_noise={} frames={} max_abs={:.7f} snr_dB={:.2f}",
                         rate, nonstationary, external, output.size(1), peak, snr);
            if (output.sizes()!=expected.sizes() || !(peak < 0.001 && snr >= 55)) return 1;
        }
    }
    _putenv_s("PYMSS_DML_MODEL_DTYPE","auto");
    rvc::models::RoformerOptions opt;
    rvc::models::roformer_device(argv[1],opt);
    opt.kernels->set_architecture(false);
    auto x = torch::full({1,3,7},70000.0f), w = torch::ones({1,7});
    if (opt.kernels->retry_float32(std::runtime_error("E_OUTOFMEMORY"))) throw std::runtime_error("retried OOM");
    bool recovered = false;
    try {
        auto overflow = opt.kernels->linear(x,w,{});
        std::println("unexpected FP16 projection {}", overflow.flatten()[0].item<float>());
    } catch (const std::runtime_error& error) {
        recovered = opt.kernels->retry_float32(error);
    }
    if (!recovered) throw std::runtime_error("FP16 range failure did not start FP32 recovery");
    auto check = [&](const auto& kernels) {
        auto got = kernels->linear(x,w,{});
        if (!(got == 490000).all().item<bool>()) throw std::runtime_error("invalid FP32 recovery");
        if (kernels->retry_float32(std::runtime_error("again"))) throw std::runtime_error("duplicate retry");
    };
    check(opt.kernels);
    rvc::models::roformer_device(argv[1],opt);
    opt.kernels->set_architecture(false);
    check(opt.kernels);
    std::println("PASS real FP16 overflow, FP32 result=490000, retry once, architecture cache and OOM");
    return 0;
} catch (const std::exception& e) { std::println(stderr,"{}",e.what()); return 1; }
