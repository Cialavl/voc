#include "pymss_runtime.hpp"
#include "rvc/models/separation_model.hpp"
#include "rvc/io/checkpoint.hpp"
#include "lib/inference/models/demucs/common/wave_demucs.hpp"
#include "lib/inference/models/demucs/htdemucs/htdemucs.hpp"
#include "lib/inference/models/vr_separator/vr_separator.hpp"
#include "detail/stem_batches.hpp"
#include "detail/cuda_autocast.hpp"
#include <ATen/Functions.h>
#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <fstream>
#ifdef RVC_HAVE_DEMUCS_YAML
#include <yaml-cpp/yaml.h>
#endif
#include <unordered_map>

namespace rvc::models {
using torch::Tensor;

bool supports_separation_architecture(std::string_view architecture, std::string_view model_name) {
    if (architecture == "vr") return vr::find(model_name) != nullptr;
    return architecture == "demucs" || architecture == "apollo" || architecture == "scnet" || architecture == "tasnet" ||
           architecture == "bandit" || architecture == "bandit_v2" || architecture == "htdemucs" ||
           architecture == "bs_roformer" || architecture == "mel_band_roformer";
}

struct SeparationModel::LegacySeparator {
    torch::Device device;
    std::unordered_map<std::string, Tensor> weights;
    std::vector<std::string> stems{"drums", "bass", "other", "vocals"};
    std::vector<std::pair<std::string, int>> blocks;
    std::optional<WaveDemucs> wave;
    std::optional<HTDemucs> hybrid;
    std::optional<V3Demucs> v3;
    int segment = 352800;
    int64_t width{};
    bool tta, standardize, normalize;
    bool pymss_amp;
    LegacyDemixOptions demix;
    int64_t hop{};

    LegacySeparator(const std::filesystem::path& path, torch::Device target, const RoformerOptions& options)
        : device(target), tta(options.tta), standardize(options.standardize.value_or(false)),
          normalize(options.normalize_outputs), pymss_amp(options.pymss_config && target.is_cuda()), demix(options.legacy) {
        if (options.kernels) throw std::invalid_argument("旧式分轨模型支持 CPU 或 CUDA");
        auto package = io::load_checkpoint_value(path);
        if (!package) throw std::runtime_error(package.error());
        const io::Value* state = &*package;
        const io::Value* klass = nullptr;
        const io::Value* kwargs = nullptr;
        const io::Value* args = nullptr;
        if (package->is_sequence() && package->as_sequence().size() >= 4) {
            const auto& parts = package->as_sequence();
            klass = &parts[0]; args = &parts[1]; kwargs = &parts[2]; state = &parts[3];
        } else if (package->is_dict() && package->find("state")) {
            klass = package->find("klass"); args = package->find("args");
            kwargs = package->find("kwargs"); state = package->find("state");
        }
        const bool is_wave = klass ? klass->is_global() && klass->global_name() == "Demucs" &&
                klass->global_module() == "demucs.model" : state->find("encoder.0.0.weight") != nullptr;
        const bool is_hybrid = klass && klass->is_global() && klass->global_name()=="HDemucs" &&
                               klass->global_module()=="demucs.hdemucs";
        const bool is_v3 = klass && klass->is_global() && klass->global_name()=="Demucs" &&
                           klass->global_module()=="demucs.demucs";
        if (klass && !is_wave && !is_hybrid && !is_v3 && (!klass->is_global() || klass->global_name() != "ConvTasNet"))
            throw std::invalid_argument("该 .th 文件的分轨架构尚未接入");
        io::Value parameters = io::Value::dict();
        if (is_wave) {
            constexpr const char* names[] = {"sources","audio_channels","channels","depth","rewrite","glu",
                "rescale","resample","upsample","kernel_size","stride","growth","lstm_layers","context",
                "normalize","samplerate","segment_length"};
            if (args && args->is_sequence()) {
                const auto& positional = args->as_sequence();
                if (positional.size() > std::size(names)) throw std::invalid_argument("Demucs 参数过多");
                for (size_t i=0; i<positional.size(); ++i)
                    parameters.set(io::Value::string(names[i]), positional[i]);
            }
            if (kwargs) for (const auto& [k,v] : kwargs->as_dict()) parameters.set(k,v);
            kwargs = &parameters;
            if (auto rate = kwargs->find("samplerate"); rate && rate->as_int() != 44100)
                throw std::invalid_argument("该旧式分轨模型需要 44100 Hz 权重");
            segment = 40 * 44100;
        }
        if (kwargs && kwargs->is_dict()) {
            if (auto value = kwargs->find("segment_length")) segment = static_cast<int>(value->as_int());
            if ((is_hybrid || is_v3) && kwargs->find("segment"))
                segment=static_cast<int>(44100*kwargs->find("segment")->as_double());
        }
        if (segment < 2 || segment > (is_v3 || is_hybrid ? 44100*120 : 2'000'000)) throw std::invalid_argument("旧式分轨模型的分段长度无效");
        if (demix.shifts < 0 || !(demix.overlap >= 0 && demix.overlap < 1))
            throw std::invalid_argument("旧式分轨模型要求 shifts >= 0 且 0 <= overlap < 1");
        hop = static_cast<int64_t>((1.0 - demix.overlap) * segment);
        if (demix.split && hop == 0) throw std::invalid_argument("旧式分轨模型重叠导致步长为零");
        for (const auto& [key,value] : state->as_dict())
            if (key.is_string() && value.is_tensor()) weights.emplace(key.as_string(), value.as_tensor().to(device, torch::kFloat));
        if (is_hybrid || is_v3) {
            if (!kwargs || !kwargs->is_dict()) throw std::invalid_argument("Missing Demucs configuration");
            auto* sources=kwargs->find("sources");
            if ((!sources || sources->is_null()) && args && args->is_sequence() && !args->as_sequence().empty())
                sources=&args->as_sequence().front();
            if (!sources || !sources->is_sequence() || sources->as_sequence().empty())
                throw std::invalid_argument("Missing Demucs source names");
            stems.clear();
            for (const auto &v:sources->as_sequence()) stems.push_back(v.as_string());
            if (is_v3) {
                if (const auto* rate=kwargs->find("samplerate"); rate && rate->as_int()!=44100)
                    throw std::invalid_argument("Unsupported v3 Demucs sample rate");
                v3.emplace(weights,*kwargs);
                return;
            }
            const auto number=[&](const char* key,double fallback) {
                const auto* value=kwargs->find(key);
                return value ? value->as_double() : fallback;
            };
            const auto flag=[&](const char* key,bool fallback) {
                const auto* value=kwargs->find(key);
                return value ? value->as_bool() : fallback;
            };
            const auto *bands=kwargs->find("multi_freqs");
            if (!flag("hybrid",true) || !flag("cac",true) || number("wiener_iters",0)!=0 ||
                number("end_iters",0)!=0 || number("audio_channels",2)!=2 || number("samplerate",44100)!=44100)
                throw std::invalid_argument("Unsupported legacy hybrid Demucs configuration");
            HTDemucsConfig config{static_cast<int64_t>(number("nfft",4096)),static_cast<int64_t>(number("stride",4)),0,
                static_cast<int64_t>(number("norm_groups",4)),1,static_cast<int64_t>(stems.size()),
                number("freq_emb",0.2),number("emb_scale",10),0,0,true,flag("hybrid_old",false),
                static_cast<int64_t>(number("time_stride",2))};
            if (bands && !bands->is_null()) {
                double previous=0;
                for (const auto &v:bands->as_sequence()) {
                    const auto ratio=v.as_double();
                    if (!(ratio>previous && ratio<1)) throw std::invalid_argument("Invalid Demucs band split");
                    config.split_ratios.push_back(ratio);
                    previous=ratio;
                }
            }
            hybrid.emplace(weights,config);
            return;
        }
        if (is_wave) {
            wave.emplace(weights, kwargs, klass != nullptr, path.stem().wstring().starts_with(L"demucs_unittest"));
            stems = wave->stems;
            return;
        }
        const auto& encoder = weights.at("encoder.conv1d_U.weight");
        width = encoder.size(2);
        if (encoder.size(1) != 2 || width < 2 || width % 2 ||
            weights.at("separator.network.3.weight").size(0) != 4 * encoder.size(0))
            throw std::invalid_argument("期望双声道四轨 TasNet 权重");
        for (int repeat = 0;; ++repeat) {
            const auto prefix = std::format("separator.network.2.{}.", repeat);
            if (!weights.contains(prefix + "0.net.0.weight")) break;
            for (int index = 0;; ++index) {
                auto block = prefix + std::to_string(index) + ".net.";
                if (!weights.contains(block + "0.weight")) break;
                if (index > 20) throw std::invalid_argument("无效的 TasNet 空洞卷积层数");
                blocks.emplace_back(std::move(block), 1 << index);
            }
        }
        if (blocks.empty()) throw std::invalid_argument("TasNet 权重缺少时序卷积层");
    }

    Tensor norm(const Tensor& x, const std::string& prefix, bool global) const {
        auto mean = x.mean(1, true);
        if (global) mean = mean.mean(2, true);
        const auto centered = x - mean;
        const auto variance = global ? centered.pow(2).mean(1, true).mean(2, true) : x.var(1, false, true);
        return weights.at(prefix + ".gamma") * centered / (variance + 1e-8).pow(0.5) + weights.at(prefix + ".beta");
    }

    static Tensor convolution(const Tensor& input, const Tensor& kernel, int64_t stride = 1,
                              int64_t padding = 0, int64_t dilation = 1, int64_t groups = 1) {
        return at::conv1d(input, kernel, {}, stride, padding, dilation, groups);
    }

    Tensor predict(const Tensor& clip, std::stop_token stop) const {
        const auto stride = width / 2;
        const auto wave = clip.size(1) < width ? torch::constant_pad_nd(clip, {0,width-clip.size(1)},0) : clip;
        const auto encoded = convolution(wave.unsqueeze(0), weights.at("encoder.conv1d_U.weight"), stride).relu();
        auto hidden = convolution(norm(encoded,"separator.network.0",false), weights.at("separator.network.1.weight"));
        for (const auto& [key,dilation] : blocks) {
            if (stop.stop_requested()) return {};
            auto y = at::prelu(convolution(hidden, weights.at(key+"0.weight")), weights.at(key+"1.weight"));
            y = norm(y,key+"2",true);
            const auto& kernel = weights.at(key+"3.net.0.weight");
            y = convolution(y, kernel, 1, (kernel.size(2)-1)*dilation/2, dilation, y.size(1));
            y = norm(at::prelu(y, weights.at(key+"3.net.1.weight")), key+"3.net.2", true);
            hidden = convolution(y, weights.at(key+"3.net.3.weight")) + hidden;
        }
        const auto mask = convolution(hidden, weights.at("separator.network.3.weight"))
            .reshape({4, encoded.size(1), -1}).relu();
        const auto frames = encoded.size(2);
        const auto decoded = at::linear((encoded * mask).transpose(1,2), weights.at("decoder.basis_signals.weight"))
            .reshape({4,frames,2,width}).transpose(1,2);
        auto out = torch::zeros({4,2,(frames+1)*stride}, encoded.options());
        for (int half = 0; half < 2; ++half) {
            out.narrow(2,half*stride,frames*stride).add_(decoded.narrow(3,half*stride,stride).reshape({4,2,-1}));
        }
        if (out.size(2) < clip.size(1)) out = torch::constant_pad_nd(out, {0,clip.size(1)-out.size(2)},0);
        return out.narrow(2,0,clip.size(1));
    }

    Tensor predict_chunk(const Tensor& mix, int64_t start, int64_t count, std::stop_token stop) const {
        const auto padded_range = [](const Tensor& audio, int64_t offset, int64_t size, int64_t target) {
            const int64_t begin = offset - (target - size) / 2;
            const int64_t end = begin + target;
            const auto left = std::max<int64_t>(0, begin), right = std::min(audio.size(1), end);
            auto slice = audio.narrow(1, left, right - left);
            if (left != begin || right != end) slice = torch::constant_pad_nd(slice, {left-begin,end-right}, 0);
            return slice;
        };
        const auto forward = [&](const Tensor& audio, int64_t offset, int64_t size) -> Tensor {
            if (hybrid) return hybrid->forward(audio.narrow(1,offset,size).unsqueeze(0)).squeeze(0);
            if (!wave && !v3) return predict(audio.narrow(1, offset, size), stop);
            auto input = padded_range(audio,offset,size,wave ? wave->valid_length(size) : v3->valid_length(size));
            auto result = wave ? wave->forward(input,stop) : v3->forward(input,stop);
            if (!result.defined()) return {};
            return result.narrow(-1, (result.size(-1) - size) / 2, size);
        };
        const auto run = [&](const Tensor& audio, int64_t offset, int64_t size) {
            auto result = forward(audio, offset, size);
            if (pymss_amp && result.defined() && !stop.stop_requested() && !at::isfinite(result).all().item<bool>()) {
                // Some real HDemucs checkpoints overflow on CUDA under AMP.
                // Retry the same context and shift before overlap or averaging.
                const auto precision = scoped_cuda_autocast(true, false);
                result = forward(audio, offset, size);
            }
            return result;
        };
        if (demix.shifts == 0) return run(mix, start, count);
        constexpr int64_t margin = 44100 / 2;
        // Upstream TensorChunk takes context from the surrounding track before
        // zero-padding at the physical ends, including at interior window edges.
        auto padded = padded_range(mix, start, count, count + 2 * margin);
        thread_local std::mt19937 generator(std::random_device{}());
        std::uniform_int_distribution<int64_t> offset(0, margin);
        auto total = torch::zeros({static_cast<int64_t>(stems.size()), 2, count}, mix.options());
        for (int i = 0; i < demix.shifts; ++i) {
            if (stop.stop_requested()) return {};
            const auto begin = offset(generator);
            const auto lead = margin - begin;
            const auto result = run(padded, begin, count + lead);
            if (!result.defined()) return {};
            total += result.narrow(2, lead, count);
        }
        return total / demix.shifts;
    }

    std::vector<RoformerStem> separate(const Tensor& stereo, size_t first_stem, size_t stem_count, std::stop_token stop,
        const std::function<void(float)>& progress) const {
        const auto precision=scoped_cuda_autocast(pymss_amp,true);
        auto input = stereo.to(device,torch::kFloat);
        if (input.dim() != 2 || input.size(0) != 2 || input.size(1) < 1)
            throw std::invalid_argument("TasNet 需要非空立体声音频");
        const int64_t length = input.size(1);
        double mean = 0, deviation = 1;
        if (standardize) {
            const auto mono = input.mean(0);
            mean = mono.mean().item<double>(); deviation = mono.std(false).item<double>();
            if (deviation == 0) deviation = 1;
            input = (input - mean) / deviation;
        }
        const auto triangle = torch::cat({torch::arange(1, segment/2+1,input.options()),
                                          torch::arange(segment-segment/2,0,-1,input.options())});
        const auto weight = triangle / triangle.max();
        const int variants = tta ? 3 : 1;
        auto sum = torch::zeros({static_cast<int64_t>(stem_count),2,length},input.options());
        for (int v = 0; v < variants; ++v) {
            const auto mix = v == 1 ? input.flip({0}) : v == 2 ? -input : input;
            if (!demix.split) {
                auto out = predict_chunk(mix, 0, length, stop);
                if (!out.defined()) return {};
                out = out.narrow(0, first_stem, stem_count);
                sum += v == 1 ? out.flip({1}) : v == 2 ? -out : out;
                if (progress) progress(static_cast<float>(v + 1) / variants);
                continue;
            }
            auto out = torch::zeros_like(sum);
            auto total = torch::zeros({length},input.options());
            for (int64_t start=0; start<length; start+=hop) {
                if (stop.stop_requested()) return {};
                const auto count = std::min<int64_t>(segment,length-start);
                const auto part = predict_chunk(mix,start,count,stop);
                if (!part.defined()) return {};
                const auto w = weight.narrow(0,0,count);
                out.narrow(2,start,count).add_(part.narrow(0, first_stem, stem_count)*w);
                total.narrow(0,start,count).add_(w);
                if (progress) progress(static_cast<float>(v + static_cast<double>(start+count)/length)/variants);
            }
            out /= total;
            sum += v == 1 ? out.flip({1}) : v == 2 ? -out : out;
        }
        sum = (sum / variants) * deviation + mean;
        if (normalize) {
            const auto peak = sum.abs().max().item<double>();
            if (std::isfinite(peak) && peak > 0) sum *= std::pow(10.,-0.01/20.) / peak;
        }
        sum = sum.cpu();
        std::vector<RoformerStem> result;
        for (size_t i = 0; i < stem_count; ++i) result.push_back({stems[first_stem+i], sum.select(0, i)});
        return result;
    }
};

struct SeparationModel::LegacyBag {
    std::vector<std::unique_ptr<LegacySeparator>> members;
    std::vector<std::vector<float>> weights;
    std::vector<double> totals;
    bool normalize{};

#ifdef RVC_HAVE_DEMUCS_YAML
    LegacyBag(const std::filesystem::path& config, const YAML::Node& bag, torch::Device device, RoformerOptions options)
        : normalize(options.normalize_outputs) {
        const auto names=bag["models"];
        if (!names.IsSequence() || !names.size()) throw std::invalid_argument("Demucs 模型组需要非空 models 列表");
        const auto coefficients=bag["weights"];
        if (coefficients && (!coefficients.IsSequence() || coefficients.size()!=names.size()))
            throw std::invalid_argument("Demucs 模型组权重行数不匹配");
        options.normalize_outputs=false;
        auto dir=config.parent_path();
        if (dir.empty()) dir=".";
        for (size_t i=0;i<names.size();++i) {
            const auto name=names[i].as<std::string>();
            if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")!=name.npos)
                throw std::invalid_argument("Demucs 模型组成员名无效");
            std::vector<std::filesystem::path> matches;
            for(const auto& entry:std::filesystem::directory_iterator(dir))
                if(entry.is_regular_file() && entry.path().extension()==".th" && entry.path().filename().string().starts_with(name))
                    matches.push_back(entry.path());
            if(matches.empty()) throw std::invalid_argument("找不到 Demucs 模型组成员："+name);
            std::ranges::sort(matches);
            auto member=std::make_unique<LegacySeparator>(matches.front(),device,options);
            if(i && member->stems!=members.front()->stems) throw std::invalid_argument("Demucs 模型组音轨不一致");
            if(const auto segment=bag["segment"];segment && !segment.IsNull()) {
                const double samples=segment.as<double>()*44100;
                if(!(samples>=2 && samples<=2000000)) throw std::invalid_argument("Demucs 模型组分段长度无效");
                member->segment=static_cast<int>(samples);
                member->hop=static_cast<int64_t>((1.-member->demix.overlap)*member->segment);
                if(member->demix.split && !member->hop) throw std::invalid_argument("分轨步长为零");
            }
            const auto count=member->stems.size();
            if (!i) totals.assign(count,0.);
            auto row=coefficients ? coefficients[i].as<std::vector<float>>() : std::vector<float>(count,1.f);
            if(row.size()!=count) throw std::invalid_argument("Demucs 模型组每轨权重数不匹配");
            for(size_t j=0;j<count;++j) {
                if(!std::isfinite(row[j])) throw std::invalid_argument("Demucs 模型组权重必须是有限值");
                totals[j]+=row[j];
            }
            members.push_back(std::move(member));
            weights.push_back(std::move(row));
        }
        for(const auto total:totals) if(total==0) throw std::invalid_argument("Demucs 模型组音轨总权重为零");
    }
#endif

    std::vector<RoformerStem> separate(const Tensor& input, size_t first_stem, size_t stem_count, std::stop_token stop,
        const std::function<void(float)>& progress) const {
        std::vector<RoformerStem> result;
        for(size_t i=0;i<members.size();++i) {
            auto part=members[i]->separate(input,first_stem,stem_count,stop,[&](float value){
                if(progress) progress(static_cast<float>((i+static_cast<double>(value))/members.size()));
            });
            if(stop.stop_requested() || part.empty()) return {};
            for(size_t j=0;j<part.size();++j) {
                part[j].audio.mul_(weights[i][first_stem+j]);
                if(i) result[j].audio.add_(part[j].audio);
            }
            if(!i) result=std::move(part);
        }
        double peak=0;
        for(size_t j=0;j<result.size();++j) {
            result[j].audio.div_(totals[first_stem+j]);
            if(normalize) peak=std::max(peak,result[j].audio.abs().max().item<double>());
        }
        if(normalize && peak>0) for(auto& stem:result) stem.audio.mul_(std::pow(10.,-0.01/20.)/peak);
        return result;
    }
};

SeparationModel::SeparationModel(const std::filesystem::path& weights, const std::filesystem::path& config,
                                 torch::Device device, const RoformerOptions& options)
    : legacy_stem_batch_size_(options.normalize_outputs ? 0 : options.stem_batch_size.value_or(0)) {
    const auto load_neural_model = [&](const std::filesystem::path& metadata) {
        auto configured = options;
        configured.pymss_config = true;
#ifndef RVC_PYMSS_WORKER
        const auto exe = PymssRuntime::executable();
        if (!options.kernels && (device.is_cpu() || device.is_cuda()) && std::filesystem::is_regular_file(exe))
            runtime_ = std::make_unique<PymssRuntime>(exe,weights,metadata,device,configured);
        else
#endif
        roformer_ = std::make_unique<Roformer>(weights,metadata,device,configured);
    };
    const auto filename = weights.filename().u8string();
    if (const auto* preset = vr::find({reinterpret_cast<const char*>(filename.data()), filename.size()})) {
        vr_ = std::make_unique<VrSeparator>(weights, device, options, *preset);
        return;
    }
    // PyMSS accepts inference.use_amp for any model. Only VR reads that field.
    auto vr_options=options.vr;
    vr_options.amp=VrInferenceOptions{}.amp;
    if (vr_options != VrInferenceOptions{}) throw std::invalid_argument("VR parameters require a VR preset");
    const bool yaml = weights.extension()==".yaml" || weights.extension()==".yml";
    if (weights.extension()==".th" || yaml) {
        auto metadata=yaml ? weights : config;
#ifdef RVC_PYMSS_LEGACY_RUNTIME
        const auto exe = PymssRuntime::executable();
        if (!options.kernels && device.is_cuda() && std::filesystem::is_regular_file(exe)) {
            runtime_ = std::make_unique<PymssRuntime>(exe, weights, metadata, device, options, true);
            return;
        }
#endif
#ifdef RVC_HAVE_DEMUCS_YAML
        if (!yaml && metadata.empty()) {
            auto sidecar=weights;
            for (const auto extension : {".yaml",".yml"}) {
                sidecar.replace_extension(extension);
                if (std::filesystem::is_regular_file(sidecar)) { metadata=sidecar; break; }
            }
        }
#endif
        if (!metadata.empty()) {
#ifdef RVC_HAVE_DEMUCS_YAML
            std::ifstream stream(metadata);
            if(!stream) throw std::invalid_argument("无法打开 Demucs 模型配置");
            const auto document=YAML::Load(stream);
            if (!yaml && document.IsMap() && document["model"] && document["model"].IsScalar() &&
                document["model"].as<std::string>() == "htdemucs") {
                if (options.legacy != LegacyDemixOptions{})
                    throw std::invalid_argument("Legacy split options require classic Demucs weights");
                load_neural_model(metadata);
                return;
            }
            if(document.IsMap() && document["models"]) {
                bag_=std::make_unique<LegacyBag>(metadata,document,device,options);
                return;
            }
            if(yaml) throw std::invalid_argument("Demucs YAML 缺少 models 列表");
#else
            throw std::invalid_argument("当前构建缺少解析 Demucs 配置的 yaml-cpp");
#endif
        }
        legacy_=std::make_unique<LegacySeparator>(weights,device,options);
    }
    else {
        if (options.legacy != LegacyDemixOptions{})
            throw std::invalid_argument("shifts、split 和 overlap 适用于旧式 Demucs/TasNet 权重");
        load_neural_model(config);
    }
}
SeparationModel::~SeparationModel() = default;
int SeparationModel::sample_rate() const { return runtime_ ? runtime_->sample_rate() : legacy_ || bag_ || vr_ ? 44100 : roformer_->sample_rate(); }
const std::vector<std::string>& SeparationModel::instruments() const {
    if (runtime_) return runtime_->instruments();
    if (vr_) return vr_->stems;
    return bag_ ? bag_->members.front()->stems : legacy_ ? legacy_->stems : roformer_->instruments();
}
std::vector<RoformerStem> SeparationModel::separate(const Tensor& input, std::stop_token stop,
    const std::function<void(float)>& progress) const {
    if (runtime_) return runtime_->separate(input,stop,progress);
    if(vr_) return vr_->separate(input,stop,progress);
    if (roformer_) return roformer_->separate(input, stop, progress);
    return infer_stem_batches(instruments().size(), legacy_stem_batch_size_, stop, progress,
        [&](size_t first, size_t count, const auto& update) {
            return bag_ ? bag_->separate(input, first, count, stop, update)
                        : legacy_->separate(input, first, count, stop, update);
        });
}
} // namespace rvc::models
