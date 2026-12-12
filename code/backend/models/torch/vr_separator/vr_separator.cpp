module;
#include <torch/types.h>
#include <torch/csrc/autograd/InferenceMode.h>

#include <ATen/autocast_mode.h>
#include <c10/util/ScopeExit.h>
#include <cmath>
#ifdef RVC_VR_SOXR
#include <windows.h>
#include <soxr.h>
#endif

module voc.models.vr_separator.vr_separator;
import std;
import rvc.models.vr_dsp;

extern "C++" {
namespace rvc::models {
namespace {
using torch::Tensor;

Tensor resample(const Tensor& stereo, int from, int to, std::string_view mode) {
    if (from == to) return stereo;
#ifdef RVC_VR_SOXR
    if (mode != "polyphase") {
#ifdef RVC_VR_SOXR_STATIC
        // PyMSS uses soxr_hq when its optional sinc or resampy provider is absent.
        const auto create = &soxr_create;
        const auto process = &soxr_process;
        const auto release = &soxr_delete;
#else
        // Legacy SDK path: carry soxr.dll beside the module and resolve it lazily.
        static const auto module = [] {
            std::wstring path(32768, L'\0');
            const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (!length || length == path.size()) return HMODULE{};
            path.resize(length);
            return LoadLibraryExW((std::filesystem::path(path).parent_path() / L"media" / L"soxr.dll").c_str(),
                                  nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        }();
        const auto create = module ? reinterpret_cast<decltype(&soxr_create)>(GetProcAddress(module,"soxr_create")) : nullptr;
        const auto process = module ? reinterpret_cast<decltype(&soxr_process)>(GetProcAddress(module,"soxr_process")) : nullptr;
        const auto release = module ? reinterpret_cast<decltype(&soxr_delete)>(GetProcAddress(module,"soxr_delete")) : nullptr;
#endif
        if (create && process && release) {
            const auto frames = stereo.size(1), count = (frames * to + from - 1) / from;
            auto cpu = stereo.to(torch::kCPU, torch::kFloat32).contiguous();
            auto output = torch::zeros({cpu.size(0), count + 1}, cpu.options());
            for (int64_t c = 0; c < cpu.size(0); ++c) {
                const char* error = nullptr;
                std::unique_ptr<struct soxr, decltype(&soxr_delete)> state(
                    create(from, to, 1, &error, nullptr, nullptr, nullptr), release);
                if (!state || error) throw std::runtime_error("Cannot initialize VR resampler");
                size_t used = 0, written = 0, tail = 0;
                auto* dst = output.data_ptr<float>() + c * (count + 1);
                error = process(state.get(),cpu.data_ptr<float>() + c * frames, frames, &used, dst, count + 1, &written);
                if (error || used != static_cast<size_t>(frames)) throw std::runtime_error("VR resampling failed");
                error = process(state.get(),nullptr,0,nullptr,dst+written,count+1-written,&tail);
                if (error || written + tail + 1 < static_cast<size_t>(count)) throw std::runtime_error("Incomplete VR resampling");
            }
            return output.narrow(1,0,count).to(stereo.device());
        }
    }
#endif
    return vr::polyphase(stereo, from, to);
}

Tensor channels(const Tensor& x, std::string_view mode, bool inverse) {
    auto l = x[0], r = x[1];
    if (mode == "reverse") return x.flip({1});
    if (mode == "mid_side") return inverse ? torch::stack({l+r/2,l-r/2}) : torch::stack({(l+r)/2,l-r});
    if (mode == "mid_side_b2") return inverse ? torch::stack({r/1.25+l*.4,l/1.25-r*.4}) : torch::stack({r+l*.5,l-r*.5});
    if (mode == "mid_side_c") return inverse ? torch::stack({l/1.0625-r/4.25,r/1.0625+l/4.25}) : torch::stack({l+r*.25,r-l*.25});
    if (mode == "stereo_n") return inverse ? torch::stack({l-r*.25,r-l*.25}) : torch::stack({(l+r*.25)/.9375,(r+l*.25)/.9375});
    return x;
}

std::string_view legacy_channels(const vr::Parameters& p) {
    if (p.reverse) return "reverse";
    if (p.mid_side) return "mid_side";
    if (p.mid_side_b2) return "mid_side_b2";
    return {};
}

void filter_bins(Tensor spec, int start, int stop, bool lowpass, bool recurrent) {
    if (start <= 0 || start == stop) return;
    if (lowpass) {
        spec.slice(1,stop).zero_();
        for (int b = start; b < stop; ++b)
            spec.select(1,b).mul_(static_cast<double>(stop-b-1) / (stop-start));
    } else {
        spec.slice(1,0,stop+1).zero_();
        // VR 5.1 builds its high-pass mask with an inclusive linspace.
        const int end = recurrent ? start+1 : start;
        for (int b = stop+1; b <= end; ++b)
            spec.select(1,b).mul_(static_cast<double>(b-stop-1) / (start-stop));
    }
}
} // namespace

VrSeparator::VrSeparator(const std::filesystem::path& path, torch::Device device,
                         const RoformerOptions& options, const vr::Preset& preset)
    : VrNetwork(path,device), stems{std::string(preset.primary), std::string(preset.secondary)},
      params_(preset.params), device_(device), options_(options),
      recurrent_(weights_.contains("stg1_low_band_net.0.lstm_dec2.lstm.weight_ih_l0")) {
    if (options.kernels || options.legacy != LegacyDemixOptions{})
        throw std::invalid_argument("VR separation requires CPU or CUDA and VR inference parameters");
    if (weight("out.weight").dim() != 4 || weight("out.weight").size(0) != 2)
        throw std::invalid_argument("Invalid VR mask checkpoint");
    if (options.vr.window <= (recurrent_ ? 128 : 256))
        throw std::invalid_argument("VR window_size must exceed the model's two context margins");
    configure_convolutions(options.vr.fuse_conv_bn, options.vr.channels_last && device.is_cuda());
}

Tensor VrSeparator::predict(const Tensor& magnitude, int shift, std::stop_token stop) const {
    const int width = options_.vr.window, offset = recurrent_ ? 64 : 128, stride = width-2*offset;
    const auto frames = magnitude.size(2);
    auto padded = torch::constant_pad_nd(magnitude,{offset+shift,offset+stride-frames%stride+shift});
    auto patches = padded.unfold(2,width,stride).permute({2,0,1,3});
    const int batch = options_.batch_size > 0 ? options_.batch_size : 2;
    std::vector<Tensor> blocks;
    const bool previous = at::autocast::is_autocast_enabled(at::kCUDA);
    if (device_.is_cuda()) at::autocast::set_autocast_enabled(at::kCUDA, options_.vr.amp);
    const auto restore = c10::make_scope_exit([&] {
        if (device_.is_cuda()) at::autocast::set_autocast_enabled(at::kCUDA, previous);
    });
    for (int64_t i = 0; i < patches.size(0); i += batch) {
        if (stop.stop_requested()) return {};
        auto x = patches.slice(0,i,i+batch).contiguous(device_.is_cuda() && options_.vr.channels_last
            ? torch::MemoryFormat::ChannelsLast : torch::MemoryFormat::Contiguous);
        auto mask = recurrent_ ? cascaded_mask(x,params_.bins) : aspp_mask(x,params_.bins);
        blocks.push_back(mask.to(torch::kFloat32).slice(3,offset,width-offset).permute({1,2,0,3}).flatten(2));
    }
    return torch::cat(blocks,2).narrow(2,shift,frames);
}

Tensor VrSeparator::reconstruct(const Tensor& combined, const Tensor& high_end) const {
    Tensor result;
    int offset = 0;
    for (size_t i = 0; i < params_.bands.size(); ++i) {
        const auto& b = params_.bands[i];
        auto spec = torch::zeros({2,b.fft/2+1,combined.size(2)},combined.options());
        const int height = b.stop-b.first;
        spec.slice(1,b.first,b.stop).copy_(combined.slice(1,offset,offset+height));
        if (i+1 == params_.bands.size() && high_end.defined() && high_end.size(1)) {
            const auto end = params_.pre_start - 10;
            const auto mirror = combined.slice(1,end-high_end.size(1),end).abs().flip({1});
            const auto source = high_end.narrow(2,0,combined.size(2));
            if (mirror.sizes() != source.sizes()) throw std::invalid_argument("VR high-end mirror width mismatch");
            const auto reflected = torch::polar(mirror,torch::angle(source));
            spec.slice(1,b.fft/2-high_end.size(1),b.fft/2).copy_(
                torch::where(source.abs() <= reflected.abs(),source,reflected));
        }
        offset += height;
        if (i || params_.bands.size() == 1) filter_bins(spec,b.hp_start,b.hp_stop-1,false,recurrent_);
        if (i+1 < params_.bands.size()) filter_bins(spec,b.lp_start,b.lp_stop,true,recurrent_);
        auto window = torch::hann_window(b.fft,spec.options().dtype(torch::kFloat32));
        auto band = channels(torch::istft(spec,b.fft,b.hop,b.fft,window),
                             recurrent_ ? b.channel_mode : legacy_channels(params_),true);
        result = result.defined() ? result+band : band;
        if (i+1 < params_.bands.size()) result = resample(result,b.rate,params_.bands[i+1].rate,"soxr_hq");
    }
    return resample(result,params_.bands.back().rate,44100,"soxr_hq");
}

std::vector<RoformerStem> VrSeparator::separate(const Tensor& stereo,std::stop_token stop,
                                               const std::function<void(float)>& progress) const {
    const torch::InferenceMode guard;
    if (stereo.dim()!=2 || stereo.size(0)!=2 || !stereo.size(1))
        throw std::invalid_argument("VR input must contain two nonempty channels");
    auto audio = stereo.to(device_,torch::kFloat32);
    std::vector<Tensor> specs(params_.bands.size());
    Tensor high_end;
    int rate = 44100;
    int64_t frames = std::numeric_limits<int64_t>::max();
    for (size_t i = params_.bands.size(); i-- > 0;) {
        if (stop.stop_requested()) return {};
        const auto& b = params_.bands[i];
        audio = resample(audio,rate,b.rate,b.resampler);
        rate = b.rate;
        auto wave = recurrent_ ? audio : channels(audio,legacy_channels(params_),false);
        auto win = torch::hann_window(b.fft,audio.options());
        auto spec = torch::stft(wave,b.fft,b.hop,b.fft,win,true,"constant",false,true,true);
        if (recurrent_) spec = channels(spec,b.channel_mode,false);
        if (options_.vr.high_end && i+1 == params_.bands.size()) {
            const int height = b.fft/2 - b.stop + params_.pre_stop - params_.pre_start;
            high_end = spec.slice(1,b.fft/2-height,b.fft/2);
        }
        specs[i] = spec.slice(1,b.first,b.stop);
        frames = std::min(frames,spec.size(2));
    }
    for (auto& spec : specs) spec = spec.narrow(2,0,frames);
    auto combined = torch::cat(specs,1);
    combined = torch::constant_pad_nd(combined,{0,0,0,params_.bins+1-combined.size(1)});
    if (params_.pre_start > 0) {
        if (recurrent_ || params_.bands.size()==1)
            filter_bins(combined,params_.pre_start,params_.pre_stop,true,recurrent_);
        else {
            double gain = 1.;
            for (int b=params_.pre_start+1; b<params_.pre_stop; ++b) {
                gain = std::pow(10.,-(b-params_.pre_start)*(3.5-gain)/20.);
                combined.select(1,b).mul_(gain);
            }
        }
    }
    auto magnitude = vr::normalized_magnitude(combined);
    auto mask = predict(magnitude,0,stop);
    if (!mask.defined()) return {};
    if (options_.tta) {
        auto shifted = predict(magnitude,(options_.vr.window-(recurrent_ ? 128 : 256))/2,stop);
        if (!shifted.defined()) return {};
        mask = (mask + shifted)*.5;
    }
    const int split = params_.bands.front().stop;
    auto aggression = options_.vr.aggression / 50.;
    if (aggression != 0.) {
        if (stems.front()=="Vocals") aggression = 1. - aggression;
        auto strength = torch::full({2,1,1}, aggression, mask.options());
        strength[0].add_(params_.correction_left);
        strength[1].add_(params_.correction_right);
        mask.slice(1,0,split).pow_(1 + strength / 3);
        mask.slice(1,split).pow_(1 + strength);
    }
    if (options_.vr.postprocess) {
        const auto active = mask.amin({0,1}).gt(options_.vr.threshold).to(torch::kCPU).contiguous();
        const auto* flags = active.data_ptr<bool>();
        auto weight = torch::zeros({frames},mask.options());
        const auto fade = torch::linspace(0.,1.,32,weight.options());
        int64_t previous = -1;
        for (int64_t frame = 0; frame < frames;) {
            if (!flags[frame]) { ++frame; continue; }
            auto start = frame;
            while (frame < frames && flags[frame]) ++frame;
            const auto end = frame-1;
            if (end-start <= 64) continue;
            if (previous >= 0 && start-previous < 32) start = previous-64;
            if (start) weight.slice(0,start,start+32).copy_(fade);
            else start -= 32;
            weight.slice(0,end-32,end).copy_(fade.flip({0}));
            weight.slice(0,start+32,end-32).fill_(1.);
            previous = end;
        }
        mask.add_(weight*(1-mask));
    }
    if (stop.stop_requested()) return {};
    std::vector<RoformerStem> result{{stems[0],reconstruct(mask*combined,high_end).cpu()},
                                     {stems[1],reconstruct((1-mask)*combined,high_end).cpu()}};
    if (stems[1]=="Aspiration") {
        auto wave = result[1].audio;
        result[0].audio = (wave[1]-wave[0]).unsqueeze(0);
        result[1].audio = wave.narrow(0,0,1);
    }
    if (options_.normalize_outputs) {
        const auto peak = std::max(result[0].audio.abs().max().item<float>(),result[1].audio.abs().max().item<float>());
        if (peak>0) for (auto& stem:result) stem.audio.mul_(std::pow(10.,-.01/20.)/peak);
    }
    if (progress) progress(1.f);
    return result;
}
} // namespace rvc::models
} // extern "C++"
