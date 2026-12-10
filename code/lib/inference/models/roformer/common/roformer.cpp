#include "rvc/models/roformer.hpp"

#include "rvc/io/checkpoint.hpp"
#include "lib/inference/models/scnet/scnet.hpp"
#include "lib/inference/models/apollo/apollo.hpp"
#include "lib/inference/models/bandit/common/bandit.hpp"
#include "lib/inference/models/demucs/htdemucs/htdemucs.hpp"
#include "lib/inference/models/roformer/bs_roformer/hyperace.hpp"
#include "detail/stem_batches.hpp"
#include "detail/cuda_autocast.hpp"

#include <ATen/Functions.h>
#if defined(RVC_WITH_CUDA) || defined(GSV_WITH_CUDA)
#if __has_include(<ATen/native/transformers/cuda/sdp_utils.h>)
#include <ATen/native/transformers/cuda/sdp_utils.h>
#else
#include <ATen/native/transformers/sdp_utils_cpp.h>
// The Windows cu128 SDK exports the three selectors but omits the CUDA header.
namespace sdp {
TORCH_CUDA_CPP_API bool can_use_cudnn_attention(const sdp_params&, bool);
TORCH_CUDA_CPP_API bool can_use_flash_attention(const sdp_params&, bool);
TORCH_CUDA_CPP_API bool can_use_mem_efficient_attention(const sdp_params&, bool);
}
#endif
#include <ATen/ops/_scaled_dot_product_cudnn_attention.h>
#include <ATen/ops/_scaled_dot_product_attention_math.h>
#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention.h>
#endif
#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <limits>
#include <charconv>
#include <cctype>
#include <cmath>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#ifdef RVC_HAVE_DEMUCS_YAML
#include <yaml-cpp/yaml.h>
#endif

namespace rvc::models {
namespace {

namespace fs = std::filesystem;
using torch::Tensor;
using Fields = std::unordered_map<std::string, std::vector<std::string>>;

std::string trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == text.npos) return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1));
}

std::string unquote(std::string value) {
    if (value.size() > 1 && (value.front() == '\'' || value.front() == '"') && value.front() == value.back()) {
        return value.substr(1, value.size() - 2);
    }
    return value;
}


// Roformer YAML stores the inference settings in four top-level sections. Read
// their scalar and list entries, including the tagged lists emitted upstream.
Fields read_config(const fs::path& path) {
    if (path.empty()) return {};
    std::ifstream input(path);
    if (!input) {
        const auto display = path.u8string();
        throw std::runtime_error("无法打开 Roformer 配置: " +
                                 std::string(reinterpret_cast<const char*>(display.data()), display.size()));
    }
    Fields fields;
#ifdef RVC_HAVE_DEMUCS_YAML
    const auto document=YAML::Load(input);
    if (!document.IsMap()) throw std::invalid_argument("PyMSS 配置需要 YAML 映射");
    for (const auto& section : document) {
        if (!section.second.IsMap()) continue;
        const auto prefix=section.first.Scalar()+".";
        for (const auto& field : section.second) {
            const auto key=prefix+field.first.Scalar();
            const auto& node=field.second;
            if (node.IsScalar()) fields[key]={node.Scalar()};
            else if (node.IsNull()) fields.try_emplace(key);
            else if (node.IsSequence()) {
                auto& values=fields[key];
                for (const auto& item : node) if (item.IsScalar()) values.push_back(item.Scalar());
            }
        }
    }
#else
    std::string section, key, line;
    while (std::getline(input, line)) {
        if (line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        const bool top_level = !line.empty() && line.front() != ' ' && line.front() != '\t';
        auto value = trim(std::string_view(line).substr(0, line.find('#')));
        if (value.empty() || value == "---" || value == "...") continue;
        if (value.starts_with("- ")) {
            if (!key.empty()) fields[key].push_back(unquote(trim(std::string_view(value).substr(2))));
            continue;
        }
        const auto colon = value.find(':');
        if (colon == value.npos) continue;
        const auto name = trim(std::string_view(value).substr(0, colon));
        if (top_level) {
            section = name;
            key.clear();
            continue;
        }
        key = section + "." + name;
        value = trim(std::string_view(value).substr(colon + 1));
        if (value.empty() || value == "!!python/tuple") {
            fields.try_emplace(key);
            continue;
        }
        if (value.starts_with('[')) {
            while (!value.ends_with(']')) {
                if (!std::getline(input,line)) throw std::invalid_argument("PyMSS 配置中的列表缺少 ]");
                value+=" "+trim(std::string_view(line).substr(0,line.find('#')));
                value=trim(value);
            }
            std::string_view items(value);
            items.remove_prefix(1);
            items.remove_suffix(1);
            while (!items.empty()) {
                const auto comma = items.find(',');
                const auto entry=trim(items.substr(0, comma));
                if (!entry.empty()) fields[key].push_back(unquote(entry));
                if (comma == items.npos) break;
                items.remove_prefix(comma + 1);
            }
        } else {
            fields[key] = {unquote(std::move(value))};
        }
    }
#endif
    if (input.bad()) throw std::runtime_error("读取 Roformer 配置失败");
    return fields;
}

std::string scalar(const Fields& fields, const std::string& key, std::string fallback) {
    if (const auto found = fields.find(key); found != fields.end() && found->second.size() == 1) {
        return found->second.front();
    }
    return fallback;
}

std::int64_t integer(const Fields& fields, const std::string& key, std::int64_t fallback, std::int64_t min,
                     std::int64_t max) {
    const auto value = scalar(fields, key, std::to_string(fallback));
    std::int64_t number = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (error != std::errc{} || end != value.data() + value.size() || number < min || number > max) {
        throw std::invalid_argument("Roformer 配置数值无效: " + key);
    }
    return number;
}

double number(const Fields& fields, const std::string& key, double fallback) {
    const auto value = scalar(fields,key,std::to_string(fallback));
    double result{};
    const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),result);
    if (error!=std::errc{} || end!=value.data()+value.size() || !std::isfinite(result))
        throw std::invalid_argument("Invalid numeric configuration: "+key);
    return result;
}

bool flag(const Fields& fields, const std::string& key, bool fallback) {
    const auto value = scalar(fields, key, fallback ? "true" : "false");
    if (value == "true" || value == "True" || value == "1") return true;
    if (value == "false" || value == "False" || value == "0") return false;
    throw std::invalid_argument("Roformer 配置布尔值无效: " + key);
}

std::string key_at(const std::string& prefix, std::int64_t index) {
    return prefix + "." + std::to_string(index);
}

enum class CudaAttention { Default, Auto, Cudnn, Flash, Efficient, Math };

std::optional<bool> directml_half(const Fields& fields, const RoformerOptions& options) {
    auto dtype = trim(options.model_dtype.value_or(scalar(fields, "inference.model_dtype", "")));
    if (dtype.empty()) return std::nullopt;
    std::ranges::transform(dtype, dtype.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (dtype.starts_with("torch.")) dtype.erase(0, 6);
    if (dtype == "fp16" || dtype == "half" || dtype == "float16") return true;
    if (dtype == "auto" || dtype == "fp32" || dtype == "float" || dtype == "float32") return false;
    throw std::invalid_argument("model_dtype must be auto, float16 or float32");
}

CudaAttention cuda_attention_mode(std::string name) {
    for (auto& ch : name) {
        if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
        if (ch == '-') ch = '_';
    }
    if (name.empty() || name == "cudnn" || name == "cudnn_attn" || name == "cudnn_attention") return CudaAttention::Cudnn;
    if (name == "auto") return CudaAttention::Auto;
    if (name == "flash" || name == "flash_attention") return CudaAttention::Flash;
    if (name == "efficient" || name == "memory_efficient" || name == "mem_efficient") return CudaAttention::Efficient;
    if (name == "math") return CudaAttention::Math;
    // The upstream falls back to ordinary SDPA when optional xFormers is unavailable.
    if (name == "default" || name == "sdpa" || name == "torch" || name == "xformers") return CudaAttention::Default;
    throw std::invalid_argument("Invalid cuda_attention_backend: " + name);
}

#if defined(RVC_WITH_CUDA) || defined(GSV_WITH_CUDA)
Tensor try_cuda_attention(CudaAttention mode, const Tensor& q, const Tensor& k, const Tensor& v,
                          const std::optional<double>& scale) {
    const sdp::sdp_params params{q,k,v,{},0.,false,false};
    try {
        switch (mode) {
        case CudaAttention::Cudnn:
            if (sdp::can_use_cudnn_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_cudnn_attention(q,k,v,{},false,0.,false,false,scale));
            break;
        case CudaAttention::Flash:
            if (q.size(-1) % 8 == 0 && sdp::can_use_flash_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_flash_attention(q,k,v,0.,false,false,scale));
            break;
        case CudaAttention::Efficient:
            if (sdp::can_use_mem_efficient_attention(params,false))
                return std::get<0>(at::_scaled_dot_product_efficient_attention(q,k,v,{},false,0.,false,scale));
            break;
        case CudaAttention::Math:
            return std::get<0>(at::_scaled_dot_product_attention_math(q,k,v,{},0.,false,{},scale));
        default: break;
        }
    } catch (const c10::OutOfMemoryError&) { throw; }
      catch (const c10::Error&) { /* Retry with the source's next available SDPA backend. */ }
    return {};
}
#endif

Tensor normalize(const Tensor& x) {
    return x / torch::linalg_vector_norm(x, 2, {-1}, true).clamp_min(1e-12);
}

Tensor rotary(const Tensor& input, const Tensor& angles) {
    auto pairs = input.unflatten(-1, {-1, 2});
    if (input.is_cuda() && input.scalar_type() == at::kHalf) {
        const auto phase = angles.slice(-1, 0, angles.size(-1), 2).to(input.scalar_type());
        const auto rotation = at::complex(phase.cos(), phase.sin());
        return at::view_as_real(at::view_as_complex(pairs) * rotation).reshape_as(input);
    }
    const auto rotated = torch::stack({-pairs.select(-1, 1), pairs.select(-1, 0)}, -1).flatten(-2);
    return input * angles.cos() + rotated * angles.sin();
}

std::vector<std::vector<std::int64_t>> mel_bands(int rate, std::int64_t fft, std::int64_t bands) {
    const auto max = 15.0 + std::log((rate / 2.0) / 1000.0) * 27 / std::log(6.4);
    const auto max_mel = rate / 2.0 < 1000 ? (rate / 2.0) / (200.0 / 3.0) : max;
    const auto boundary = [&](std::int64_t point) {
        const auto mel = max_mel * point / (bands + 1);
        return mel < 15.0 ? mel * (200.0 / 3.0) : 1000.0 * std::exp((mel - 15.0) * std::log(6.4) / 27);
    };
    std::vector<std::vector<std::int64_t>> output(static_cast<std::size_t>(bands));
    for (std::int64_t band = 0; band < bands; ++band) {
        const auto low = boundary(band), high = boundary(band + 2);
        for (std::int64_t bin = 0; bin <= fft / 2; ++bin) {
            const auto hz = static_cast<double>(bin) * rate / fft;
            if ((hz > low && hz < high) || (band == 0 && bin == 0) ||
                (band == bands - 1 && bin == fft / 2)) {
                output[band].push_back(bin);
            }
        }
    }
    return output;
}

bool safe_stem(std::string_view name) {
    return !name.empty() && name != "." && name != ".." &&
           name.find_first_of("/\\<>:\"|?*\r\n") == name.npos && name.find('\0') == name.npos;
}

fs::path checkpoint_for_config(const fs::path& checkpoint, const Fields& settings) {
    // The Apollo presets identify the sample rate and window in milliseconds.
    // Their published tensor-only exports take precedence over training archives.
    if (settings.contains("model.sr") && settings.contains("model.win") && settings.contains("model.feature_dim")) {
        auto sibling = checkpoint;
        if (checkpoint.has_extension()) {
            sibling.replace_extension(".pymss_state_dict.pt");
            if (fs::is_regular_file(sibling)) return sibling;
        }
        sibling = checkpoint;
        sibling += ".pymss_state_dict.pt";
        if (fs::is_regular_file(sibling)) return sibling;
    }
    return checkpoint;
}

} // namespace

struct Roformer::Model {
    Model(const fs::path& checkpoint, const fs::path& config, torch::Device target_device, RoformerOptions options)
        : device(target_device), kernels(options.kernels), independent_windows(kernels || options.overlap_samples >= 0) {
        const auto settings = read_config(config);
        const auto use_half = directml_half(settings, options);
        const auto loaded = rvc::io::load_checkpoint_value(checkpoint_for_config(checkpoint, settings));
        if (!loaded) throw std::runtime_error(loaded.error());
        const auto* state = &*loaded;
        if (!state->is_dict()) throw std::runtime_error("Roformer 权重需要张量字典");
        for (const char* wrapper : {"state","state_dict","model_state_dict"}) {
            if (const auto* nested=state->find(wrapper); nested && nested->is_dict()) { state=nested; break; }
        }
        const bool hyperace = state->find("mask_estimators.0.segm.backbone.stem.dwconv.weight") != nullptr;
        const bool packaged_half=device.is_cuda() && (options.pymss_config || hyperace || state->find("crosstransformer.layers.0.linear1.weight")) &&
            flag(settings,"training.use_amp",true);
        const bool pack_cuda_masks=options.pymss_config && device.is_cuda() && !kernels;
        for (const auto& [key, value] : state->as_dict()) {
            if (key.is_string() && value.is_tensor() && value.as_tensor().is_floating_point()) {
                const auto& name=key.as_string();
                auto dtype=packaged_half || name.find(".freq_weights/")!=std::string::npos ?
                    value.as_tensor().scalar_type() : torch::kFloat32;
                // A four-stem XL model has 5.66 GiB of mask projections. Build
                // its packed parameters from the checkpoint's CPU storage so
                // the GPU never needs both the original and packed copies.
                const bool pack_later=pack_cuda_masks && name.starts_with("mask_estimators.") && name.find(".to_freqs.")!=name.npos;
                weights.emplace(name,value.as_tensor().to(pack_later ? torch::Device(at::kCPU) : device,dtype));
            }
        }
        rate = static_cast<int>(integer(settings, "audio.sample_rate", 44100, 1000, 192000));
        const bool is_scnet = weights.contains("encoder.0.SDlayer.convs.0.weight");
        const bool is_apollo=weights.contains("net.0.band_net.cos_freq") && weights.contains("BN.0.0.weight");
        const bool bandit_v2=weights.contains("band_split.norm_fc_modules.0.combined.0.weight");
        const bool is_bandit=bandit_v2 || weights.contains("bsrnn.band_split.norm_fc_modules.0.norm.weight");
        const bool hybrid=weights.contains("encoder.0.conv.weight") && weights.contains("tencoder.0.conv.weight") &&
            weights.contains("crosstransformer.layers.0.linear1.weight");
        controls_autocast = device.is_cuda() && (hybrid || is_bandit || hyperace || options.pymss_config);
        cuda_attention = cuda_attention_mode(options.cuda_attention_backend.value_or(
            scalar(settings, "inference.cuda_attention_backend", controls_autocast ? "cudnn" : "default")));
        autocast = controls_autocast && flag(settings, "training.use_amp", true);
        if (hybrid && kernels) throw std::invalid_argument("HTDemucs supports CPU and CUDA");
        const std::string bandit_section=bandit_v2 ? "kwargs." : "model.";
        if (is_bandit && kernels) throw std::invalid_argument("Bandit supports CPU and CUDA");
        if (is_apollo && kernels) throw std::invalid_argument("Apollo 支持 CPU 或 CUDA");
        if (is_scnet && kernels) throw std::invalid_argument("SCNet 支持 CPU 或 CUDA");
        fft = integer(settings, is_scnet ? "model.nfft" : "model.stft_n_fft", is_scnet ? 4096 : 2048, 16, 32768);
        if (is_apollo) fft = integer(settings,"model.sr",rate,1000,192000)*integer(settings,"model.win",20,1,1000)/1000;
        win = integer(settings, is_scnet ? "model.win_size" : "model.stft_win_length", fft, 16, fft);
        hop = is_apollo ? fft/2 : integer(settings, is_scnet ? "model.hop_size" : "model.stft_hop_length", is_scnet ? 1024 : 441, 1, win / 2);
        if (is_bandit) {
            fft=integer(settings,bandit_section+"n_fft",2048,16,32768);
            win=integer(settings,bandit_section+"win_length",fft,1,fft);
            hop=integer(settings,bandit_section+"hop_length",512,1,win);
        }
        channels = is_scnet ? integer(settings,"model.audio_channels",2,1,2) : (flag(settings, "model.stereo", true) ? 2 : 1);
        chunk = integer(settings, "audio.chunk_size", 352800, fft + 1, 2'000'000);
        if (kernels) {
            chunk = 88200;
            if (!options.chunk_samples) {
                options.overlap_samples = 22050;
                options.batch_size = 1;
            } else if (options.overlap_samples == -1) {
                options.overlap_samples = 22050;
            }
        }
        if (options.chunk_samples) {
            chunk = *options.chunk_samples;
            if (chunk <= fft || chunk > 2'000'000)
                throw std::invalid_argument("PyMSS chunk_size 必须大于 FFT 长度且不超过 2000000");
        }
        if (hybrid) {
            rate=static_cast<int>(integer(settings,"training.samplerate",44100,1000,192000));
            chunk=rate*integer(settings,"training.segment",10,1,2'000'000/rate);
            fft=integer(settings,"htdemucs.nfft",4096,16,32768);
            channels=integer(settings,"training.channels",2,1,2);
        }
        standardize = options.standardize.value_or(flag(settings, "inference.normalize", false));
        normalize_outputs = options.normalize_outputs;
        stem_batch_size = options.stem_batch_size ? *options.stem_batch_size :
            static_cast<int>(integer(settings, "inference.stem_batch_size", 0,
                std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
        overlap = integer(settings, "inference.num_overlap", 2, 1, chunk);
        batch_size = integer(settings, "inference.batch_size", 2, 1, 32);
        if (options.overlap_samples >= chunk || options.overlap_samples < -1 ||
            options.batch_size < 0 || options.batch_size > 32) {
            throw std::invalid_argument("PyMSS 重叠采样数或批大小无效");
        }
        if (hybrid || is_scnet || is_apollo || is_bandit || options.pymss_config) {
            independent_windows = true;
            if (options.overlap_samples == -1)
                options.overlap_samples = static_cast<int>(integer(settings, "inference.overlap_size", chunk/2, 0, chunk-1));
        }
        step = independent_windows ? chunk - options.overlap_samples : chunk / overlap;
        if (options.batch_size != 0) batch_size = options.batch_size;
        if (hybrid) {
            // 上游 HDemucs 配置普遍带空的 multi_freqs 列表（等价于单 STFT）。
            // 只有非空多频 STFT 才超出当前实现范围。
            const auto multi_freqs = settings.find("htdemucs.multi_freqs");
            if (scalar(settings,"htdemucs.t_emb","sin")!="sin" || !flag(settings,"htdemucs.cac",true) ||
                !flag(settings,"htdemucs.t_norm_first",true) || !flag(settings,"htdemucs.t_gelu",true) ||
                flag(settings,"htdemucs.t_group_norm",false) || flag(settings,"htdemucs.t_norm_in_group",false) ||
                flag(settings,"htdemucs.use_train_segment",false) ||
                (multi_freqs != settings.end() && !multi_freqs->second.empty()) ||
                integer(settings,"htdemucs.t_sin_random_shift",0,0,10000)!=0)
                throw std::invalid_argument("Unsupported HTDemucs configuration");
            source_count=settings.at("training.instruments").size();
            HTDemucsConfig parameters{fft,integer(settings,"htdemucs.stride",4,1,32),
                integer(settings,"htdemucs.t_heads",8,1,512),integer(settings,"htdemucs.norm_groups",4,1,512),
                integer(settings,"htdemucs.num_subbands",1,1,fft/2),static_cast<int64_t>(source_count),
                number(settings,"htdemucs.freq_emb",0.2),number(settings,"htdemucs.emb_scale",10),
                number(settings,"htdemucs.t_max_period",10000),number(settings,"htdemucs.t_weight_pos_embed",1)};
            htdemucs=std::make_unique<HTDemucs>(weights,parameters);
            configure_stems(settings);
            return;
        }
        if (is_bandit) {
            const auto& heads=settings.at(bandit_section+"stems");
            if (scalar(settings,bandit_section+(bandit_v2?"band_type":"band_specs"),"musical")!="musical" ||
                !flag(settings,bandit_section+"center",true) || !flag(settings,bandit_section+"onesided",true) ||
                !flag(settings,bandit_section+"complex_mask",true) ||
                scalar(settings,bandit_section+"hidden_activation","Tanh")!="Tanh")
                throw std::invalid_argument("Unsupported Bandit spectral or mask configuration");
            bandit=std::make_unique<Bandit>(weights,bandit_v2,integer(settings,bandit_section+"fs",44100,1,192000),
                fft,hop,win,integer(settings,bandit_section+"n_bands",64,2,4096),heads,
                flag(settings,bandit_section+"normalized",true),scalar(settings,bandit_section+"pad_mode","constant"),
                flag(settings,bandit_section+"use_freq_weights",true));
            source_count=heads.size();
            configure_stems(settings);
            return;
        }
        if (is_apollo) {
            apollo=std::make_unique<Apollo>(weights,fft);
            source_count=1;
            configure_stems(settings);
            return;
        }
        if (is_scnet) {
            std::array<double,3> fractions{0.175,0.392,0.433};
            std::array<int64_t,3> strides{1,4,16};
            const auto read_three = [&](const char* name, auto& values) {
                const auto found = settings.find(name);
                if (found == settings.end()) return;
                if (found->second.size()!=values.size()) throw std::invalid_argument(name);
                for (size_t i=0;i<values.size();++i) {
                    const auto& text=found->second[i];
                    const auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),values[i]);
                    if (ec!=std::errc{} || end!=text.data()+text.size()) throw std::invalid_argument(name);
                }
            };
            read_three("model.band_SR", fractions);
            read_three("model.band_stride", strides);
            scnet=std::make_unique<ScNet>(weights,fractions,strides,fft,hop,win,flag(settings,"model.normalized",true),channels);
            source_count=scnet->sources();
            configure_stems(settings);
            return;
        }
        dimension = weight("band_split.to_features.0.1.weight").size(0);
        normalized = flag(settings, "model.stft_normalized", false);
        flash = flag(settings, "model.flash_attn", true);
        // The pinned PyMSS constructors discard this legacy training setting.
        skip = !options.pymss_config && flag(settings, "model.skip_connection", false);
        mel = !weights.contains("final_norm.gamma");
        fit_mel_output = mel && options.pymss_config && !flag(settings,"model.match_input_audio_length",false);
        if (kernels) kernels->set_architecture(mel, use_half);
        if (settings.contains("model.freqs_per_bands") == mel &&
            (settings.contains("model.freqs_per_bands") || settings.contains("model.num_bands"))) {
            throw std::invalid_argument("Roformer 配置与权重的频带架构不匹配");
        }
        for (std::int64_t band = 0;; ++band) {
            const auto key = key_at("band_split.to_features", band) + ".1.weight";
            if (!weights.contains(key)) break;
            dims.push_back(weight(key).size(1));
        }
        for (std::int64_t layer = 0; weights.contains(key_at("layers", layer) + ".0.layers.0.0.norm.gamma"); ++layer) {
            const auto root = key_at("layers", layer);
            transformer.push_back(root);
        }
        if (dims.empty() || transformer.empty()) throw std::runtime_error("Roformer 频带或注意力层为空");
        normalize_shared_rotary();
        for (std::int64_t stem = 0; weights.contains(key_at("mask_estimators", stem) + ".to_freqs.0.0.0.weight"); ++stem) {
            stem_prefixes.push_back(key_at("mask_estimators", stem) + ".to_freqs");
        }
        if (stem_prefixes.empty()) throw std::runtime_error("Roformer 没有掩码估计器");
        if (hyperace) {
            const auto mode = options.mask_mode.value_or(scalar(settings, "inference.mask_mode", "no_segm"));
            if (mode != "no_segm" && mode != "segm_only" && mode != "full")
                throw std::invalid_argument("HyperACE mask_mode must be full, no_segm or segm_only");
            use_segmentation = mode != "no_segm";
            use_band_mask = mode != "segm_only";
        }
        source_count=stem_prefixes.size();
        configure_stems(settings);
        configure_bands(settings);
        if (options.pymss_config && device.is_cuda() && !kernels) {
            for (size_t start=0;start<dims.size();) {
                size_t end=start+1;
                while (end<dims.size() && dims[end]==dims[start]) ++end;
                std::vector<Tensor> gamma, matrix, bias;
                for(size_t i=start;i<end;++i) {
                    const auto name=key_at("band_split.to_features",i);
                    gamma.push_back(weight(name+".0.gamma"));
                    matrix.push_back(weight(name+".1.weight"));
                    bias.push_back(weight(name+".1.bias"));
                }
                // Group parameters use the dtype of the real input spectrogram.
                feature_groups.push_back({static_cast<int64_t>(end-start),dims[start],
                    at::stack(gamma).to(at::kFloat),at::stack(matrix).to(at::kFloat),at::stack(bias).to(at::kFloat)});
                start=end;
            }
            if (use_band_mask) {
                const size_t batch = normalize_outputs || stem_batch_size <= 0 ? source_count :
                    std::min(source_count, static_cast<size_t>(stem_batch_size));
                for (size_t first=0; first<source_count; first+=batch) {
                    const auto n=std::min(batch,source_count-first);
                    if (n==1) prepare_mask_groups(stem_prefixes[first]);
                    else prepare_multistem_mask(first,n);
                }
            }
            for (auto it=weights.begin(); it!=weights.end();) {
                if (!it->second.is_cpu()) { ++it; continue; }
                if (!use_band_mask) it=weights.erase(it);
                else { it->second=it->second.to(device); ++it; }
            }
        }
        window = torch::hann_window(win, torch::TensorOptions().device(device).dtype(torch::kFloat32));
    }

    // PyMSS 在时间、频率两个 transformer 层级上各只注册一个 RotaryEmbedding，
    // 而检查点按层保存多份表。load_state_dict 逐键覆盖同一个参数，最后加载的一份生效。
    // 合并模型（各层表不同）因此在源项目里所有层都使用最后一层的表；这里按同样语义归一。
    void normalize_shared_rotary() {
        constexpr std::string_view suffix = ".rotary_embed.freqs";
        struct Candidate { std::int64_t block = -1, inner = -1; std::string name; };
        Candidate time_table, freq_table;
        const auto consider = [](Candidate& candidate, std::int64_t block, std::int64_t inner,
                                 const std::string& name) {
            if (block > candidate.block || (block == candidate.block && inner >= candidate.inner))
                candidate = {block, inner, name};
        };
        const auto parts = [](std::string_view text) {
            std::vector<std::string_view> result;
            while (true) {
                const auto dot = text.find('.');
                result.push_back(text.substr(0, dot));
                if (dot == text.npos) break;
                text.remove_prefix(dot + 1);
            }
            return result;
        };
        for (const auto& [name, value] : weights) {
            if (!name.ends_with(suffix)) continue;
            const auto fields = parts(name);
            if (fields.size() < 8 || fields[0] != "layers" || fields[3] != "layers") continue;
            std::int64_t block = -1, group = -1, inner = -1;
            try {
                block = std::stoll(std::string(fields[1]));
                group = std::stoll(std::string(fields[2]));
                inner = std::stoll(std::string(fields[4]));
            } catch (...) {
                continue;
            }
            if (block < 0 || inner < 0 || group < 0 || group > 1) continue;
            consider(group == 0 ? time_table : freq_table, block, inner, name);
        }
        const auto apply = [this, &parts](const Candidate& candidate, std::int64_t group) {
            if (candidate.name.empty()) return;
            const auto source = weights.find(candidate.name);
            if (source == weights.end()) return;
            for (auto& [name, value] : weights) {
                if (!name.ends_with(suffix)) continue;
                const auto fields = parts(name);
                if (fields.size() < 8 || fields[0] != "layers" || fields[3] != "layers") continue;
                std::int64_t candidate_group = -1;
                try {
                    candidate_group = std::stoll(std::string(fields[2]));
                } catch (...) {
                    continue;
                }
                if (candidate_group == group) value = source->second;
            }
        };
        apply(time_table, 0);
        apply(freq_table, 1);
    }

    void configure_stems(const Fields& settings) {
        const auto instruments = settings.find("training.instruments");
        stems = instruments == settings.end() ? std::vector<std::string>{"vocals", "other"} : instruments->second;
        const auto target = scalar(settings, "training.target_instrument",
                                   settings.contains("training.target_instrument") ? "" : "vocals");
        const bool target_only = target != "null" && target != "~" && target != "None" && !target.empty();
        if (target_only) {
            if (source_count != 1 || stems.size() < 2 ||
                std::ranges::find(stems, target) == stems.end()) {
                throw std::invalid_argument("Roformer 单目标与配置中的音轨不匹配");
            }
            const auto residual = std::ranges::find_if(stems, [&](const auto& name) { return name != target; });
            if (residual == stems.end()) throw std::invalid_argument("Roformer 缺少残差音轨名");
            stems = {target, *residual};
        } else if (stems.size() != source_count) {
            throw std::invalid_argument("Roformer 模型输出数与配置中的音轨数量不匹配");
        }
        if (!std::ranges::all_of(stems, safe_stem)) throw std::invalid_argument("Roformer 音轨名无效");
        auto unique = stems;
        std::ranges::sort(unique);
        if (std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
            throw std::invalid_argument("Roformer 音轨名重复");
        }
        add_residual = target_only;
    }

    void configure_bands(const Fields& settings) {
        const auto frequencies = fft / 2 + 1;
        const auto frequencies_channels = frequencies * channels;
        if (!mel) {
            std::int64_t total = 0;
            const auto supplied = settings.find("model.freqs_per_bands");
            if (supplied != settings.end() && supplied->second.size() != dims.size()) {
                throw std::invalid_argument("BS-Roformer 配置与权重频带数不匹配");
            }
            for (std::size_t i = 0; i < dims.size(); ++i) {
                if (dims[i] % (channels * 2) != 0 ||
                    (supplied != settings.end() && std::to_string(dims[i] / (channels * 2)) != supplied->second[i])) {
                    throw std::invalid_argument("BS-Roformer 配置与权重频带宽度不匹配");
                }
                total += dims[i];
            }
            if (total != frequencies_channels * 2) throw std::invalid_argument("BS-Roformer STFT 频带宽度不匹配");
            return;
        }
        const auto mel_rate = integer(settings, "model.sample_rate", rate, 1000, 192000);
        const auto bands = mel_bands(static_cast<int>(mel_rate), fft, static_cast<std::int64_t>(dims.size()));
        std::vector<std::int64_t> indices;
        std::vector<float> counts(static_cast<std::size_t>(frequencies_channels));
        for (std::size_t n = 0; n < bands.size(); ++n) {
            if (static_cast<std::int64_t>(bands[n].size()) * channels * 2 != dims[n]) {
                throw std::invalid_argument("Mel-Band-Roformer 频带宽度与模型不匹配，第 " + std::to_string(n + 1) + " 带");
            }
            for (const auto bin : bands[n]) {
                for (std::int64_t channel = 0; channel < channels; ++channel) {
                    const auto index = bin * channels + channel;
                    indices.push_back(index);
                    ++counts[index];
                }
            }
        }
        if (std::ranges::find(counts, 0.0f) != counts.end()) throw std::invalid_argument("Mel 频带未覆盖全部频率");
        mel_indices = torch::tensor(indices, torch::kInt64).to(device);
        mel_counts = torch::tensor(counts, torch::kFloat32).to(device).unsqueeze(-1);
    }

    const Tensor& weight(const std::string& name) const {
        const auto it = weights.find(name);
        if (it == weights.end()) throw std::runtime_error("Roformer 缺少张量 " + name);
        return it->second;
    }

    Tensor linear(const Tensor& x, const std::string& name) const {
        const auto bias = weights.find(name + ".bias");
        if (kernels) return kernels->linear(x, weight(name + ".weight"),
            bias == weights.end() ? Tensor{} : bias->second);
        return torch::linear(x, weight(name + ".weight"),
                             bias == weights.end() ? std::nullopt : std::optional<Tensor>{bias->second});
    }

    Tensor rms(const Tensor& x, const std::string& name) const {
        if (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16)
            return at::rms_norm(x, {x.size(-1)}, weight(name + ".gamma").to(x.scalar_type()), 1e-12);
        return normalize(x) * std::sqrt(static_cast<double>(x.size(-1))) * weight(name + ".gamma");
    }

    Tensor attention(const Tensor& x, const std::string& name) const {
        const bool linear_attention = weights.contains(name + ".temperature");
        const auto input = rms(x, name + ".norm");
        const auto heads = linear_attention ? weight(name + ".temperature").size(0) : weight(name + ".to_gates.weight").size(0);
        const auto projections = linear(input, name + (linear_attention ? ".to_qkv.0" : ".to_qkv"));
        auto qkv = projections.reshape({x.size(0), x.size(1), 3, heads, -1}).permute({2, 0, 3, 1, 4});
        auto q = qkv.select(0, 0);
        auto k = qkv.select(0, 1);
        auto v = qkv.select(0, 2);
        if (linear_attention) {
            q = normalize(q.transpose(-2, -1)) * weight(name + ".temperature").exp();
            k = normalize(k.transpose(-2, -1));
            v = v.transpose(-2, -1);
        } else {
            const auto dim = q.size(-1);
            const auto rotary_weight = weights.find(name + ".rotary_embed.freqs");
            const auto freqs = rotary_weight != weights.end()
                ? rotary_weight->second : torch::exp(torch::arange(0, dim, 2, q.options()) * (-std::log(10000.0) / dim));
            const auto ranges = torch::arange(q.size(-2), q.options()).unsqueeze(-1) * freqs;
            const auto angles = torch::repeat_interleave(ranges, 2, -1);
            q = rotary(q, angles);
            k = rotary(k, angles);
        }
        const std::optional<double> scale = linear_attention ? std::optional<double>{8.0} : std::nullopt;
        Tensor output;
        if (kernels) {
            output = kernels->attention(q, k, v, scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(-1)))));
        } else if (flash) {
#if defined(RVC_WITH_CUDA) || defined(GSV_WITH_CUDA)
            if (q.is_cuda() && cuda_attention != CudaAttention::Default) {
                if (cuda_attention == CudaAttention::Auto) {
                    output = try_cuda_attention(CudaAttention::Cudnn,q,k,v,scale);
                    if (!output.defined()) output = try_cuda_attention(CudaAttention::Efficient,q,k,v,scale);
                } else output = try_cuda_attention(cuda_attention,q,k,v,scale);
            }
#endif
            if (!output.defined()) output = torch::scaled_dot_product_attention(q, k, v, {}, 0, false, scale);
        } else {
            const auto temperature = scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(-1))));
            output = torch::matmul((torch::matmul(q, k.transpose(-2, -1)) * temperature).softmax(-1), v);
        }
        if (linear_attention) {
            output = output.transpose(-1, -2);
        } else {
            output = output * linear(input, name + ".to_gates").transpose(1, 2).unsqueeze(-1).sigmoid();
        }
        return linear(output.transpose(1, 2).flatten(-2), name + (linear_attention ? ".to_out.1" : ".to_out.0"));
    }

    Tensor transform(Tensor x, const std::string& root) const {
        for (std::int64_t i = 0;; ++i) {
            const auto layer = key_at(root + ".layers", i);
            if (!weights.contains(layer + ".0.norm.gamma")) break;
            // The first operand determines the residual's output strides on CUDA.
            // Preserve the source layout for the following half-precision linear layers.
            x = attention(x, layer + ".0") + x;
            const auto ff = layer + ".1.net";
            x = linear(torch::gelu(linear(rms(x, ff + ".0"), ff + ".1")), ff + ".4") + x;
        }
        if (weights.contains(root + ".norm.gamma")) x = rms(x, root + ".norm");
        return x;
    }

    struct MaskGroup {
        Tensor weights, bias, indices;
        std::vector<int64_t> bands;

        Tensor apply(const Tensor& x) const {
            const auto count = weights.size(0);
            auto rows = x.reshape({-1, count, weights.size(2)}).transpose(0, 1);
            auto offsets = bias.to(x.scalar_type()).unsqueeze(1).expand({count, rows.size(1), -1});
            auto output = at::baddbmm(offsets, rows, weights.to(x.scalar_type()).transpose(1, 2));
            return output.transpose(0, 1).reshape({x.size(0), x.size(1), count, weights.size(1)});
        }
    };
    struct MaskLayers {
        MaskGroup first;
        std::vector<MaskGroup> last;
    };

    struct StemMaskGroup {
        std::vector<int64_t> bands;
        Tensor indices;
        std::vector<MaskGroup> layers;
    };

    Tensor pack_mask_parameters(const std::vector<std::string>& names) {
        std::vector<Tensor> values;
        values.reserve(names.size());
        const auto dtype=autocast ? at::kHalf : at::kFloat;
        for (const auto& name : names) {
            auto node=weights.extract(name);
            if (node.empty()) throw std::runtime_error("Roformer 缺少张量 "+name);
            values.push_back(node.mapped().to(dtype));
        }
        return at::stack(values).to(device);
    }

    // The reference batches projections over both selected stems and bands.
    // Two-layer heads stream bands of equal output width. Deeper heads group
    // only the stems, because their intermediate layer signatures can differ.
    void prepare_multistem_mask(size_t first, size_t count) {
        const auto prefix=stem_prefixes[first];
        const bool deep=weights.contains(key_at(prefix,0)+".0.4.weight");
        std::map<int64_t,std::vector<int64_t>> grouped;
        for (int64_t b=0; b<static_cast<int64_t>(dims.size()); ++b)
            grouped[deep ? b : dims[b]].push_back(b);
        auto& result=multistem_groups[first];
        for (const auto& [key,bands] : grouped) {
            StemMaskGroup group{bands,torch::tensor(bands,torch::kInt64).to(device),{}};
            for (int layer=0;;layer+=2) {
                const auto suffix=".0."+std::to_string(layer);
                if (!weights.contains(key_at(prefix,bands.front())+suffix+".weight")) break;
                std::vector<std::string> matrices, biases;
                for (size_t s=first; s<first+count; ++s) {
                    for (auto band : bands) {
                        const auto name=key_at(stem_prefixes[s],band)+suffix;
                        matrices.push_back(name+".weight");
                        biases.push_back(name+".bias");
                    }
                }
                group.layers.push_back({pack_mask_parameters(matrices),pack_mask_parameters(biases),{},{}});
            }
            result.push_back(std::move(group));
        }
    }

    Tensor multistem_mask(const Tensor& x, size_t first, size_t count) const {
        const auto found=multistem_groups.find(first);
        if (found==multistem_groups.end()) return {};
        const auto n=static_cast<int64_t>(count);
        std::vector<Tensor> ordered(dims.size());
        for (const auto& group : found->second) {
            const auto bands=static_cast<int64_t>(group.bands.size());
            auto y=x.index_select(2,group.indices).unsqueeze(2).expand({-1,-1,n,-1,-1}).flatten(2,3);
            for (size_t i=0; i<group.layers.size(); ++i) {
                y=group.layers[i].apply(y);
                if (i+1<group.layers.size()) y.tanh_();
            }
            auto pieces=at::glu(y,-1).to(x.scalar_type()).unflatten(2,{n,bands}).unbind(3);
            for (size_t i=0; i<group.bands.size(); ++i) ordered[group.bands[i]]=pieces[i];
        }
        return at::cat(ordered,-1).transpose(1,2);
    }

    void prepare_mask_groups(const std::string& prefix) {
        // The two-linear HyperACE head packs the first layer across all bands
        // and packs output layers sharing a width into one batched GEMM.
        std::vector<int64_t> all;
        std::map<int64_t, std::vector<int64_t>> same_width;
        int64_t hidden = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
            const auto name = key_at(prefix, i) + ".0.";
            if (!weights.contains(name + "2.bias") || !weights.contains(name + "0.bias") ||
                weights.contains(name + "4.weight")) return;
            const auto width = weight(name + "0.weight").size(0);
            if (i && hidden != width) return;
            hidden = width;
            all.push_back(i);
            same_width[weight(name + "2.weight").size(0)].push_back(i);
        }
        const auto pack = [&](const std::vector<int64_t>& bands, const char* layer) {
            std::vector<std::string> matrices, biases;
            for (const auto i : bands) {
                const auto name = key_at(prefix, i) + layer;
                matrices.push_back(name + ".weight");
                biases.push_back(name + ".bias");
            }
            return MaskGroup{pack_mask_parameters(matrices), pack_mask_parameters(biases),
                             torch::tensor(bands, torch::kInt64).to(device), bands};
        };
        MaskLayers layers{pack(all, ".0.0"), {}};
        for (const auto& [width, bands] : same_width) layers.last.push_back(pack(bands, ".0.2"));
        mask_groups.emplace(prefix, std::move(layers));
    }

    Tensor mask(const Tensor& x, const std::string& prefix) const {
        if (const auto it = mask_groups.find(prefix); it != mask_groups.end()) {
            const auto& layers = it->second;
            auto hidden = layers.first.apply(x.index_select(2, layers.first.indices)).contiguous().tanh_();
            std::vector<Tensor> bands(dims.size());
            for (const auto& group : layers.last) {
                auto outputs = at::glu(group.apply(hidden.index_select(2, group.indices)), -1).unbind(2);
                for (size_t i = 0; i < group.bands.size(); ++i) bands[group.bands[i]] = outputs[i];
            }
            return at::cat(bands, -1);
        }
        std::vector<Tensor> output;
        output.reserve(dims.size());
        for (std::size_t band = 0; band < dims.size(); ++band) {
            const auto mlp = key_at(prefix, band) + ".0";
            auto y = linear(x.select(2, band), mlp + ".0");
            for (std::int64_t i = 2; weights.contains(key_at(mlp, i) + ".weight"); i += 2) {
                y = linear(y.tanh(), key_at(mlp, i));
            }
            output.push_back(torch::glu(y, -1));
        }
        return torch::cat(output, -1);
    }

    Tensor forward(const Tensor& wave, size_t first_stem, size_t stem_count) const {
        const auto restore=scoped_cuda_autocast(controls_autocast,autocast);
        if (htdemucs || bandit) {
            const auto prediction = htdemucs ? htdemucs->forward(wave) : bandit->forward(wave);
            return prediction.narrow(1, first_stem, stem_count);
        }
        if (scnet) return scnet->forward(wave).narrow(1, first_stem, stem_count);
        if (apollo) return apollo->forward(wave).narrow(1, first_stem, stem_count);
        const auto count = wave.size(0);
        const auto samples = wave.size(2);
        const auto bins = fft / 2 + 1;
        const auto stft = torch::stft(wave.flatten(0, 1), fft, hop, win, window, true, "reflect", normalized, true, true);
        const auto frames = stft.size(2);
        const auto spec = stft.reshape({count, channels, bins, frames}).transpose(1, 2).flatten(1, 2);
        const auto selected = mel ? spec.index_select(1, mel_indices) : spec;
        const auto flattened = torch::view_as_real(selected.transpose(1, 2)).flatten(-2);
        std::vector<Tensor> features;
        std::int64_t offset = 0;
        for (const auto& group : feature_groups) {
            const auto width=group.count*group.width;
            auto rows=flattened.narrow(-1,offset,width).reshape({count,frames,group.count,group.width});
            rows=normalize(rows)*std::sqrt(static_cast<double>(group.width))*group.gamma;
            rows=rows.reshape({count*frames,group.count,group.width}).transpose(0,1);
            auto projected=at::baddbmm(group.bias.unsqueeze(1).expand({-1,rows.size(1),-1}),
                                       rows,group.weight.transpose(1,2));
            features.push_back(projected.transpose(0,1).reshape({count,frames,group.count,dimension}));
            offset+=width;
        }
        if (feature_groups.empty()) for (std::size_t i = 0; i < dims.size(); ++i) {
            const auto name = key_at("band_split.to_features", i);
            features.push_back(linear(rms(flattened.slice(-1, offset, offset + dims[i]), name + ".0"), name + ".1"));
            offset += dims[i];
        }
        auto x = feature_groups.empty() ? torch::stack(features, 2) : torch::cat(features,2);
        const auto bands = x.size(2);
        std::vector<Tensor> skips;
        for (const auto& root : transformer) {
            const auto linear_stage = weights.contains(root + ".2.layers.0.0.norm.gamma");
            if (linear_stage) x = transform(x.flatten(1, 2), root + ".0").reshape_as(x);
            for (const auto& value : skips) x = x + value;
            auto time_rows = x.transpose(1, 2).reshape({count * bands, frames, dimension});
            time_rows = transform(time_rows, root + (linear_stage ? ".1" : ".0"));
            x = time_rows.reshape({count, bands, frames, dimension}).transpose(1, 2);
            auto frequency_rows = transform(x.reshape({count * frames, bands, dimension}), root + (linear_stage ? ".2" : ".1"));
            x = frequency_rows.reshape({count, frames, bands, dimension});
            if (skip) skips.push_back(x);
        }
        if (!mel) x = rms(x, "final_norm");
        const auto masks=multistem_mask(x,first_stem,stem_count);
        std::vector<Tensor> spectra;
        spectra.reserve(stem_count);
        for (size_t index = first_stem; index < first_stem + stem_count; ++index) {
            const auto& prefix = stem_prefixes[index];
            Tensor values;
            if (use_band_mask) values = masks.defined() ? masks.select(1,index-first_stem) : mask(x,prefix);
            if (use_segmentation) {
                const auto branch = hyperace_mask(weights, key_at("mask_estimators", index) + ".segm.", x, bins);
                values = values.defined() ? values + branch : branch;
            }
            values = values.reshape({count, frames, -1, 2});
            auto estimated = torch::view_as_complex(values.contiguous()).to(spec.scalar_type()).transpose(1, 2);
            if (mel) {
                const auto index = mel_indices.reshape({1, -1, 1}).expand_as(estimated);
                estimated = torch::zeros_like(spec).scatter_add_(1, index, estimated) / mel_counts;
            }
            spectra.push_back(spec * estimated);
        }
        // PyMSS reconstructs every selected source in one inverse FFT batch.
        auto signal=at::stack(spectra,1).reshape({count,static_cast<int64_t>(stem_count),bins,channels,frames})
            .transpose(2,3).reshape({-1,bins,frames});
        const auto length=fit_mel_output ? std::nullopt : std::optional<int64_t>{samples};
        auto pcm=torch::istft(signal,fft,hop,win,window,true,normalized,true,length);
        // The Mel-Band model can return a final partial hop. PyMSS pads it
        // before applying the overlap window, also at interior chunk edges.
        if (pcm.size(-1)<samples) pcm=at::constant_pad_nd(pcm,{0,samples-pcm.size(-1)});
        return pcm.narrow(-1,0,samples).reshape({count,static_cast<int64_t>(stem_count),channels,samples});
    }

    Tensor predict_batch(const Tensor& clips, size_t first_stem, size_t stem_count) const {
        auto predict = [=](const Model& replica, const Tensor& part) {
            c10::InferenceMode inference;
            c10::DeviceGuard guard(replica.device);
            return replica.forward(part.to(replica.device), first_stem, stem_count).to(torch::kCPU);
        };
        if (replicas.empty() || clips.size(0) == 1)
            return forward(clips.to(device), first_stem, stem_count).to(torch::kCPU);
        const auto parts = clips.chunk(static_cast<int64_t>(replicas.size() + 1), 0);
        std::vector<std::future<Tensor>> pending;
        for (size_t i = 1; i < parts.size(); ++i)
            pending.push_back(std::async(std::launch::async, predict, std::cref(*replicas[i-1]), parts[i]));
        std::vector<Tensor> output{predict(*this, parts.front())};
        for (auto& task : pending) output.push_back(task.get());
        return torch::cat(output, 0);
    }

    std::vector<RoformerStem> separate_group(const Tensor& stereo, size_t first_stem, size_t stem_count, std::stop_token stop,
        const std::function<void(float)>& progress) const {
        if (stop.stop_requested()) return {};
        const auto input = channels == 1 ? stereo.mean(0, true) : stereo;
        const auto length = input.size(1);
        const auto border = chunk - step;
        const bool reflect_edges = !htdemucs && border > 0 && length > 2 * border;
        const auto mixture = reflect_edges ? torch::reflection_pad1d(input, {border, border}) : input;
        const auto samples = mixture.size(1);
        const auto fade = htdemucs ? 0 : independent_windows ? std::min(chunk / 10, border) : chunk / 10;
        auto rising = torch::linspace(0, 1, fade);
        const auto falling = torch::linspace(1, 0, fade);
        auto window_for = [&](bool first, bool last) {
            auto blend = torch::ones({chunk});
            if (fade > 0 && !first) blend.slice(0, 0, fade).copy_(rising);
            if (fade > 0 && !last) blend.slice(0, chunk - fade).copy_(falling);
            return blend;
        };
        const auto first_window = window_for(true, false);
        const auto middle_window = window_for(false, false);
        const auto last_window = window_for(false, true);
        auto result = torch::zeros({static_cast<std::int64_t>(stem_count), channels, samples});
        auto counter = torch::zeros({samples});
        std::vector<Tensor> clips;
        std::vector<std::pair<std::int64_t, std::int64_t>> positions;
        for (std::int64_t start = 0; start < samples; start += step) {
            if (stop.stop_requested()) return {};
            auto section = mixture.slice(1, start, start + chunk);
            const auto actual = section.size(1);
            if (actual < chunk) {
                section = !htdemucs && actual > chunk / 2 + 1 ? torch::reflection_pad1d(section, {0, chunk - actual})
                                                 : torch::constant_pad_nd(section, {0, chunk - actual}, 0);
            }
            clips.push_back(std::move(section));
            positions.emplace_back(start, actual);
            const bool last = start + step >= samples;
            if (last || static_cast<std::int64_t>(clips.size()) == batch_size) {
                const auto decoded = predict_batch(torch::stack(clips), first_stem, stem_count);
                if (kernels && !torch::isfinite(decoded).all().item<bool>())
                    throw std::runtime_error("PyMSS DirectML produced non-finite samples");
                // The source uses the last clip's location to choose a shared batch window.
                const auto& batch_window = start == 0 ? first_window : (last ? last_window : middle_window);
                for (std::size_t i = 0; i < positions.size(); ++i) {
                    const auto [offset, width] = positions[i];
                    auto blend = batch_window.slice(0, 0, width);
                    if (independent_windows) {
                        blend = middle_window.slice(0, 0, width);
                        if (offset == 0 || offset + width == samples) blend = blend.clone();
                        if (offset == 0) blend.slice(0, 0, fade).fill_(1);
                        if (offset + width == samples) blend.slice(0, std::max<std::int64_t>(0, width - fade)).fill_(1);
                    }
                    result.slice(-1, offset, offset + width).add_(decoded.select(0, i).slice(-1, 0, width) * blend);
                    counter.slice(0, offset, offset + width).add_(blend);
                }
                clips.clear();
                positions.clear();
                if (progress) progress(static_cast<float>(std::min(start + step, samples)) /
                                       static_cast<float>(samples));
            }
        }
        result = torch::nan_to_num(result / counter, 0.0);
        if (reflect_edges) result = result.slice(-1, border, border + length);
        std::vector<RoformerStem> output;
        for (size_t i = 0; i < stem_count; ++i) output.push_back({stems[first_stem + i], result.select(0, i)});
        if (add_residual) output.push_back({stems.back(), input - output.front().audio});
        return output;
    }

    std::vector<RoformerStem> separate(const Tensor& stereo, std::stop_token stop,
        const std::function<void(float)>& progress) const {
        return infer_stem_batches(source_count, normalize_outputs ? 0 : stem_batch_size, stop, progress,
            [&](size_t first, size_t count, const auto& update) {
                return separate_group(stereo, first, count, stop, update);
            });
    }

    torch::Device device;
    std::vector<std::unique_ptr<Model>> replicas;
    std::shared_ptr<RoformerKernels> kernels;
    std::unordered_map<std::string, Tensor> weights;
    std::unique_ptr<ScNet> scnet;
    std::unique_ptr<Apollo> apollo;
    std::unique_ptr<Bandit> bandit;
    std::unique_ptr<HTDemucs> htdemucs;
    size_t source_count{};
    std::vector<std::int64_t> dims;
    struct FeatureGroup {
        int64_t count, width;
        Tensor gamma, weight, bias;
    };
    std::vector<FeatureGroup> feature_groups;
    std::unordered_map<std::string, MaskLayers> mask_groups;
    std::map<size_t,std::vector<StemMaskGroup>> multistem_groups;
    std::vector<std::string> transformer, stem_prefixes, stems;
    Tensor window, mel_indices, mel_counts;
    std::int64_t fft{}, win{}, hop{}, chunk{}, overlap{}, step{}, batch_size{}, channels{}, dimension{};
    int rate{}, stem_batch_size{};
    CudaAttention cuda_attention = CudaAttention::Default;
    bool mel{}, fit_mel_output{}, normalized{}, flash{}, skip{}, add_residual{}, independent_windows{}, autocast{};
    bool standardize{}, normalize_outputs{};
    bool use_segmentation{}, use_band_mask{true}, controls_autocast{};
};

Roformer::Roformer(const fs::path& weights, const fs::path& config, torch::Device device, RoformerOptions options)
    : model_(std::make_unique<Model>(weights, config, device, options)), tta_(options.tta) {
    if (!device.is_cuda()) return;
    const auto count = std::min(options.cuda_device_ids.size(), static_cast<size_t>(model_->batch_size));
    for (size_t i = 1; i < count; ++i) {
        torch::Device secondary(torch::kCUDA, static_cast<c10::DeviceIndex>(options.cuda_device_ids[i]));
        model_->replicas.push_back(std::make_unique<Model>(weights, config, secondary, options));
    }
}

Roformer::~Roformer() = default;
int Roformer::sample_rate() const { return model_->rate; }
const std::vector<std::string>& Roformer::instruments() const { return model_->stems; }
std::vector<RoformerStem> Roformer::separate(const Tensor& stereo) const { return separate(stereo, {}); }
std::vector<RoformerStem> Roformer::separate(const Tensor& stereo, std::stop_token stop,
    const std::function<void(float)>& progress) const {
    if (stop.stop_requested()) return {};
    auto input = stereo;
    double mean = 0, deviation = 1;
    if (model_->standardize) {
        const auto mono = stereo.mean(0);
        mean = mono.mean().item<double>();
        deviation = mono.std(false).item<double>();
        if (deviation == 0) deviation = 1;
        input = (stereo - mean) / deviation;
    }
    std::vector<RoformerStem> output;
    try {
        output = separate_once(input, stop, progress);
    } catch (const std::exception& error) {
        if (stop.stop_requested()) return {};
        if (!model_->kernels || !model_->kernels->retry_float32(error)) throw;
        output = separate_once(input, stop, progress);
    }
    if (stop.stop_requested()) return {};
    if (model_->standardize && !output.empty()) {
        for (std::size_t i = 0; i < model_->source_count; ++i)
            output[i].audio = output[i].audio * deviation + mean;
        if (model_->add_residual) {
            const auto mix = model_->channels == 1 ? stereo.mean(0, true) : stereo;
            output.back().audio = mix - output.front().audio;
        }
    }
    if (model_->normalize_outputs) {
        double peak = 0;
        for (const auto& stem : output) peak = std::max(peak, stem.audio.abs().max().item<double>());
        if (peak > 0 && std::isfinite(peak)) {
            const auto gain = std::pow(10.0, -0.01 / 20.0) / peak;
            for (auto& stem : output) stem.audio = stem.audio * gain;
        }
    }
    return output;
}
std::vector<RoformerStem> Roformer::separate_once(const Tensor& stereo, std::stop_token stop,
    const std::function<void(float)>& progress) const {
    if (!tta_) return model_->separate(stereo, stop, progress);
    std::vector<RoformerStem> result;
    for (int variant = 0; variant < 3; ++variant) {
        if (stop.stop_requested()) return {};
        const auto input = variant == 0 ? stereo : variant == 1 ? stereo.flip({0}) : -stereo;
        auto stems = model_->separate(input, stop, [&](float fraction) {
            if (progress) progress((static_cast<float>(variant) + fraction) / 3.0f);
        });
        if (stop.stop_requested()) return {};
        if (variant == 0) result = std::move(stems);
        else for (size_t i = 0; i < result.size(); ++i)
            result[i].audio += variant == 1 ? stems.at(i).audio.flip({0}) : -stems.at(i).audio;
    }
    for (auto& stem : result) stem.audio /= 3;
    return result;
}

} // namespace rvc::models
