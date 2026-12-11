module;
// RVC DirectML 第三后端：ONNX Runtime DML EP 会话封装与三网络前向
// （对应 include/rvc/models/dml/ort_dml.hpp + wave1_dml-proto.md §8）。
//
// 设计要点
// * 数据面全在 CPU：输入/输出张量都是 CPU 连续内存（float32/int64），与 OfflinePipeline
//   现有的 host 张量完全一致；ORT 的 DML EP 负责内部设备搬运。
// * HuBERT 图一次前向同时输出 v1(256) 与 v2(768)，这里永远请求两个输出再选一个返回
//   （final_proj 分支代价可忽略，省掉按 v1/v2 建两个会话）。
// * RMVPE 只跑网络：mel 由 C++ Rmvpe::extract_mel 在 CPU 上算（float64 精度口径），帧数按
//   官方 DML 分支补齐到 32 的倍数，输出裁回原帧数后交给 Rmvpe::decode（仍在 CPU）。
// * net_g 的随机量（z_noise/src_noise）是显式图输入，由 OfflinePipeline 用 torch RNG 生成
//   （与 torch CPU 路径同 seed 同序 → 逐样本可对拍）。

#include <torch/types.h>
#include <torch/torch.h>

#include <boost/hash2/sha2.hpp>

#include <windows.h>
#include <onnxruntime_c_api.h>

#include <dxgi.h>
#include <wrl/client.h>

#include <cstring>

module rvc.models.dml;
import std;
import rvc.models.synthesizer;
import rvc.models.synthesizer_config;
import voc.inference.backends.onnxruntime;

extern "C++" {
namespace rvc::models::dml {

std::string adapter_name(int index) {
    if (index < 0) return {};
    const std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> dxgi(
        LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary);
    if (!dxgi) return {};
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactory>(GetProcAddress(dxgi.get(), "CreateDXGIFactory1"));
    if (!create) return {};
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (FAILED(create(IID_PPV_ARGS(factory.GetAddressOf())))) return {};
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapters1(static_cast<UINT>(index), adapter.GetAddressOf()))) return {};
    DXGI_ADAPTER_DESC1 description{};
    if (FAILED(adapter->GetDesc1(&description))) return {};
    const auto name = std::filesystem::path(description.Description).u8string();
    return std::string(name.begin(), name.end());
}

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load(
    const DmlOptions& options, const SynthesizerConfig& config) {
    ExpectedSignature expected;
    expected.version = config.version;
    expected.f0 = config.if_f0;
    expected.sample_rate = config.sr;
    expected.n_spk = config.spk_embed_dim;
    expected.inter_channels = config.inter_channels;
    expected.text_channels = config.text_channels();
    expected.upsample_rate_product = std::accumulate(config.upsample_rates.begin(), config.upsample_rates.end(),
                                                     int64_t{1}, std::multiplies<>{});
    return load(options, expected);
}

namespace {

namespace fs = std::filesystem;
using voc::onnxruntime::Runtime;
using voc::onnxruntime::Session;
using voc::onnxruntime::Options;
using voc::onnxruntime::Provider;
using voc::onnxruntime::Value;
using voc::onnxruntime::TensorInput;

fs::path executable_directory() {
    std::wstring path(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0 || length >= path.size()) throw std::runtime_error("无法定位 ONNX Runtime 发布目录");
    path.resize(length);
    return fs::path(path).parent_path();
}

std::shared_ptr<Runtime> load_runtime(const DmlOptions& options, const fs::path& onnx_root,
                                      std::vector<std::string>& warnings) {
    const auto exe = executable_directory();
    auto requested = options.ort_dll;
    if (requested.empty()) {
        if (const auto* path = _wgetenv(L"RVC_DML_ORT_DLL"); path && *path) requested = path;
    }
    std::vector<fs::path> candidates;
    if (!requested.empty()) candidates.push_back(fs::absolute(requested));
    candidates.push_back(exe / "onnxruntime-directml/onnxruntime.dll");
    candidates.push_back(exe / "onnxruntime.dll");
    if (!options.rvc_root.empty()) candidates.push_back(fs::absolute(options.rvc_root / "assets/onnx/onnxruntime.dll"));
    if (!onnx_root.empty()) candidates.push_back(fs::absolute(onnx_root / "onnxruntime.dll"));
    constexpr auto staging = "tmp/gsv_foxjoy/runtime/dml/runtimes/win-x64/native/onnxruntime.dll";
    candidates.push_back(exe / ".." / staging);
    candidates.push_back(exe / "../../out" / staging);
    candidates.emplace_back("onnxruntime.dll");
    auto runtime = Runtime::load(candidates, "rvc_dml", ORT_API_VERSION, exe / "voc_onnxruntime_gpu.dll");
    if (!requested.empty() && fs::absolute(requested).lexically_normal() != runtime->path().lexically_normal())
        warnings.push_back("显式指定的 ORT DLL 不可用，已采用其他候选 DLL");
    if (!runtime->supports_directml())
        warnings.push_back("DirectML EP 未就绪，请检查 voc_onnxruntime_gpu.dll 和 DirectML 原生包");
    return runtime;
}


// ---- 图 IO 名（与 tools/dml/dml_assets.py、dml_assets.hpp 保持一致）----
constexpr const char* kHubertInput = kHubertInputName;
constexpr const char* kRmvpeIn = kRmvpeInputName;

struct SessionGraph {
    std::unique_ptr<Session> session;
};

struct SessionSet {
    SessionGraph hubert;
    SessionGraph rmvpe;
    SessionGraph net_g;
};

struct CreatedSessions {
    SessionSet set;
    std::string execution_provider;  ///< "dml" / "cpu"
};

/// 一个输入张量（同时持有 torch 张量，保证 Run 期间内存有效）。
struct InputTensor {
    torch::Tensor tensor;
    ONNXTensorElementDataType type;

    TensorInput view() const {
        const auto shape = tensor.sizes();
        return {tensor.data_ptr(), tensor.nbytes(), {shape.data(), shape.size()}, type};
    }
};

void require_cpu_float(const torch::Tensor& tensor, std::string_view what) {
    if (!tensor.defined() || tensor.device().type() != torch::kCPU ||
        tensor.scalar_type() != torch::kFloat32) {
        throw std::runtime_error(std::format("DML 后端要求 {} 为 CPU float32 张量", what));
    }
}

void require_cpu_int64(const torch::Tensor& tensor, std::string_view what) {
    if (!tensor.defined() || tensor.device().type() != torch::kCPU ||
        tensor.scalar_type() != torch::kInt64) {
        throw std::runtime_error(std::format("DML 后端要求 {} 为 CPU int64 张量", what));
    }
}

/// CPU float32 张量 → ORT 输入（保持连续内存；输入必须是 CPU float32）。
InputTensor make_float_input(const torch::Tensor& source, std::string_view what) {
    require_cpu_float(source, what);
    return {source.contiguous(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
}

InputTensor make_half_input(const torch::Tensor& source) {
    if (!source.device().is_cpu()) throw std::invalid_argument("DirectML FP16 输入须位于 CPU 内存");
    return {source.contiguous(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16};
}

InputTensor make_int64_input(const torch::Tensor& source, std::string_view what) {
    require_cpu_int64(source, what);
    return {source.contiguous(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64};
}

/// 输出拷贝成 CPU float32 torch 张量（DML 图输出全部是 float32；dtype 不符即报错）。
torch::Tensor copy_float_output(const Value& output, std::string_view what) {
    const auto info = output.info();
    if (info.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error(std::format("DML 后端：{} 输出不是 float32（type={}）", what,
                                             static_cast<int>(info.type)));
    }
    const auto shape = info.shape;
    const auto count = static_cast<int64_t>(info.elements);
    torch::Tensor tensor = torch::empty(shape, torch::TensorOptions().dtype(torch::kFloat32));
    if (count > 0) {
        std::memcpy(tensor.data_ptr<float>(), output.data(),
                    static_cast<size_t>(count) * sizeof(float));
    }
    return tensor;
}

void require_names(const std::vector<std::string>& present,
                   const std::vector<std::string>& expected, std::string_view what,
                   std::string_view io) {
    for (const auto& name : expected) {
        bool found = false;
        for (const auto& candidate : present) {
            if (candidate == name) {
                found = true;
                break;
            }
        }
        if (!found) {
            std::string list;
            for (const auto& candidate : present) {
                if (!list.empty()) {
                    list += ", ";
                }
                list += candidate;
            }
            throw std::runtime_error(std::format("DML 后端：{} 缺少 {} 名 \"{}\"（实际：{}）", what,
                                                 io, name, list));
        }
    }
}

void require_input_dtype(const Session& session, const std::string& name,
                         ONNXTensorElementDataType expected, std::string_view what) {
    const auto names = session.input_names();
    const auto match = std::ranges::find(names, name);
    if (match == names.end())
        throw std::runtime_error(std::format("DML 后端：{} 缺少输入 {}", what, name));
    const auto info = session.input_info(match - names.begin());
    if (info.type != expected)
        throw std::runtime_error(std::format("DML 后端：{} 的输入 {} dtype 不符（图={} / 期望={}）",
            what, name, static_cast<int>(info.type), static_cast<int>(expected)));
}

void validate_sessions(CreatedSessions& created, bool if_f0) {
    if (created.set.hubert.session) {
        auto& hubert = *created.set.hubert.session;
        require_names(hubert.input_names(), {kHubertInput}, "hubert.onnx", "输入");
        require_names(hubert.output_names(), {kHubertV1OutputName, kHubertV2OutputName}, "hubert.onnx", "输出");
        require_input_dtype(hubert, kHubertInput, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "hubert.onnx");
    }
    if (created.set.rmvpe.session) {
        auto& rmvpe = *created.set.rmvpe.session;
        require_names(rmvpe.input_names(), {kRmvpeIn}, "rmvpe.onnx", "输入");
        require_names(rmvpe.output_names(), {kRmvpeOutputName}, "rmvpe.onnx", "输出");
        require_input_dtype(rmvpe, kRmvpeIn, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "rmvpe.onnx");
    }

    if (!created.set.net_g.session) return;
    auto& net_g = *created.set.net_g.session;
    std::vector<std::string> expected_inputs{kNetGPhone, kNetGPhoneLengths};
    if (if_f0) {
        expected_inputs.push_back(kNetGPitch);
        expected_inputs.push_back(kNetGPitchf);
    }
    expected_inputs.push_back(kNetGSid);
    expected_inputs.push_back(kNetGZNoise);
    expected_inputs.push_back(kNetGSrcNoise);
    require_names(net_g.input_names(), expected_inputs, "net_g.onnx", "输入");
    require_names(net_g.output_names(), {kNetGOutputName}, "net_g.onnx", "输出");
    require_input_dtype(net_g, kNetGPhone, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "net_g.onnx");
    require_input_dtype(net_g, kNetGPhoneLengths, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, "net_g.onnx");
    require_input_dtype(net_g, kNetGSid, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, "net_g.onnx");
    require_input_dtype(net_g, kNetGZNoise, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "net_g.onnx");
    require_input_dtype(net_g, kNetGSrcNoise, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "net_g.onnx");
    if (if_f0) {
        require_input_dtype(net_g, kNetGPitch, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, "net_g.onnx");
        require_input_dtype(net_g, kNetGPitchf, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "net_g.onnx");
    }
}

SessionSet create_all_sessions(const std::shared_ptr<Runtime>& runtime, const DmlAssetPaths& paths,
                               const Options& options) {
    SessionSet set;
    if (!paths.hubert_onnx.empty()) set.hubert.session = std::make_unique<Session>(runtime, paths.hubert_onnx, options);
    if (!paths.rmvpe_onnx.empty()) set.rmvpe.session = std::make_unique<Session>(runtime, paths.rmvpe_onnx, options);
    if (!paths.net_g_onnx.empty()) set.net_g.session = std::make_unique<Session>(runtime, paths.net_g_onnx, options);
    return set;
}

CreatedSessions create_sessions_with_fallback(const std::shared_ptr<Runtime>& runtime, const DmlAssetPaths& paths,
                                              int adapter, bool if_f0, std::vector<std::string>& warnings) {
    if (runtime->supports_directml()) {
        try {
            CreatedSessions result{create_all_sessions(runtime, paths, {Provider::DirectMl, adapter}), "dml"};
            validate_sessions(result, if_f0);
            return result;
        } catch (const std::exception& error) {
            warnings.push_back(std::format("DirectML 会话创建失败（{}），本次回退 CPU EP", error.what()));
        }
    }
    CreatedSessions result{create_all_sessions(runtime, paths, {Provider::Cpu}), "cpu"};
    validate_sessions(result, if_f0);
    return result;
}

std::vector<Value> run_graph(SessionGraph& graph, std::span<const char* const> input_names,
                             std::span<const InputTensor> inputs, std::span<const char* const> output_names,
                             std::string_view what) {
    std::vector<TensorInput> values;
    values.reserve(inputs.size());
    for (const auto& input : inputs) values.push_back(input.view());
    try {
        return graph.session->run(input_names, values, output_names);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::format("DML 后端 {} 前向失败：{}", what, error.what()));
    }
}

}  // namespace

struct DmlBackend::Impl {
    std::shared_ptr<Runtime> runtime_;
    std::shared_ptr<const Synthesizer> checkpoint_;
    SynthNetworks checkpoint_networks_;
    SessionGraph hubert_;
    SessionGraph rmvpe_;
    SessionGraph net_g_;
    DmlRuntimeInfo info_;
    int adapter_index = 0;

    bool if_f0() const { return info_.signature.f0 != 0; }
};

DmlBackend::DmlBackend(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

DmlBackend::~DmlBackend() = default;

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load(
    const DmlOptions& options, std::shared_ptr<const Synthesizer> model) {
    try {
        if (!model) return std::unexpected("DirectML 需要已加载的原始模型");
        AssetResolveOptions resolve;
        resolve.allow_generated_net_g = true;
        resolve.onnx_dir = options.onnx_dir;
        resolve.rvc_root = options.rvc_root;
        resolve.model_path = options.model_path;
        auto paths = resolve_assets(resolve);
        if (!paths) return std::unexpected(paths.error());
        const auto& config = model->config();
        if (!paths->net_g_onnx.empty()) return load(options, config);
        NetGSignature signature;
        signature.version = config.version;
        signature.f0 = config.if_f0;
        signature.sample_rate = config.sr;
        signature.n_spk = config.spk_embed_dim;
        signature.inter_channels = config.inter_channels;
        signature.text_channels = config.text_channels();
        signature.upsample_rate_product = std::accumulate(config.upsample_rates.begin(), config.upsample_rates.end(),
                                                         int64_t{1}, std::multiplies<>{});
        auto backend = load_graphs(options, *paths, signature);
        if (!backend) return backend;
        auto& impl = *(*backend)->impl_;
        impl.checkpoint_networks_ = model->directml_networks(**backend);
        impl.checkpoint_ = std::move(model);
        impl.info_.generated_net_g = true;
        return backend;
    } catch (const std::exception& error) {
        return std::unexpected(std::string("DirectML 检查点加载失败：") + error.what());
    }
}

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load(
    const DmlOptions& options, const ExpectedSignature& expected) {
    try {
        AssetResolveOptions resolve_options;
        resolve_options.onnx_dir = options.onnx_dir;
        resolve_options.rvc_root = options.rvc_root;
        resolve_options.model_path = options.model_path;
        auto paths = resolve_assets(resolve_options);
        if (!paths) {
            return std::unexpected(paths.error());
        }
        auto signature = load_net_g_signature(paths->net_g_meta);
        if (!signature) {
            return std::unexpected(signature.error());
        }
        const std::string mismatch = signature_mismatch(*signature, expected);
        if (!mismatch.empty()) {
            return std::unexpected(mismatch);
        }
        if (signature->checkpoint_size_bytes > 0 &&
            std::filesystem::file_size(options.model_path) != static_cast<uint64_t>(signature->checkpoint_size_bytes))
            return std::unexpected("DirectML 图记录的原始权重大小与当前模型不一致");
        if (!signature->checkpoint_sha256.empty()) {
            std::ifstream file(options.model_path, std::ios::binary);
            if (!file) return std::unexpected("无法打开 DirectML 原始权重进行校验");
            boost::hash2::sha2_256 digest;
            std::vector<unsigned char> block(128 * 1024);
            while (file) {
                file.read(reinterpret_cast<char*>(block.data()), block.size());
                digest.update(block.data(), static_cast<size_t>(file.gcount()));
            }
            if (!file.eof() || file.bad()) return std::unexpected("读取 DirectML 原始权重失败");
            if (boost::hash2::to_string(digest.result()) != signature->checkpoint_sha256)
                return std::unexpected("DirectML 图记录的 SHA-256 与当前模型不一致");
        }
        return load_graphs(options, *paths, *signature);
    } catch (const std::exception& error) {
        return std::unexpected(std::format("DirectML 后端初始化失败：{}", error.what()));
    }
}

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load_compute(const DmlOptions& options) {
    return load_graphs(options, {}, {});
}

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load_features(
    const DmlOptions& options, bool hubert, bool rmvpe) {
    if (!hubert && !rmvpe) return std::unexpected("DirectML 特征提取至少需要一种模型");
    DmlAssetPaths paths;
    paths.onnx_root = options.onnx_dir.empty() ? options.rvc_root / "assets/onnx" : options.onnx_dir;
    if (hubert) paths.hubert_onnx = paths.onnx_root / "hubert.onnx";
    if (rmvpe) paths.rmvpe_onnx = paths.onnx_root / "rmvpe.onnx";
    return load_graphs(options, paths, {});
}

std::expected<std::shared_ptr<DmlBackend>, std::string> DmlBackend::load_graphs(
    const DmlOptions& options, const DmlAssetPaths& paths, const NetGSignature& signature) {
    try {
        std::vector<std::string> warnings;
        auto impl = std::make_unique<Impl>();
        impl->runtime_ = load_runtime(options, paths.onnx_root, warnings);
        impl->adapter_index = options.adapter_index;
        impl->info_.ort_version = impl->runtime_->version();
        const auto library_path = impl->runtime_->path().u8string();
        impl->info_.ort_dll_path.assign(library_path.begin(), library_path.end());
        impl->info_.onnx_root = paths.onnx_root;
        impl->info_.model_dir = paths.model_dir;
        impl->info_.signature = signature;
        impl->info_.warnings = std::move(warnings);

        CreatedSessions created = create_sessions_with_fallback(
            impl->runtime_, paths, options.adapter_index,
            impl->if_f0(), impl->info_.warnings);
        impl->info_.execution_provider = created.execution_provider;
        impl->hubert_ = std::move(created.set.hubert);
        impl->rmvpe_ = std::move(created.set.rmvpe);
        impl->net_g_ = std::move(created.set.net_g);
        return std::shared_ptr<DmlBackend>(new DmlBackend(std::move(impl)));
    } catch (const std::exception& error) {
        return std::unexpected(std::format("DirectML 后端初始化失败：{}", error.what()));
    }
}

torch::Tensor DmlBackend::hubert_features(const torch::Tensor& audio_16k, bool v1) {
    auto& impl = *impl_;
    if (!impl.hubert_.session) throw std::runtime_error("DirectML HuBERT 未加载");
    torch::Tensor audio = audio_16k.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (!audio.defined() || audio.numel() <= 0) {
        throw std::runtime_error("DML HuBERT：输入音频为空");
    }
    const int64_t samples = audio.numel();
    if (samples < 400) {
        throw std::runtime_error(std::format(
            "DML HuBERT：输入太短（{} 采样），ContentVec 卷积前端至少需要 400 采样", samples));
    }
    torch::Tensor input = audio.reshape({1, samples});
    std::vector<InputTensor> inputs;
    inputs.push_back(make_float_input(input, "hubert audio"));
    std::vector<const char*> input_names{kHubertInput};
    std::vector<const char*> output_names{kHubertV1OutputName, kHubertV2OutputName};
    auto outputs = run_graph(impl.hubert_, input_names, inputs, output_names, "hubert");
    return copy_float_output(outputs[v1 ? 0 : 1], v1 ? "hubert.feat_v1" : "hubert.feat_v2");
}

std::function<torch::Tensor(const torch::Tensor&)> DmlBackend::open_fcpe(const fs::path& path) {
    if (impl_->info_.execution_provider != "dml") throw std::runtime_error("FCPE 需要 DirectML 执行提供程序");
    Options options{Provider::DirectMl, impl_->adapter_index};
    if (const auto* profile = _wgetenv(L"RVC_FCPE_ORT_PROFILE"); profile && *profile)
        options.profile = profile;
    auto state = std::make_shared<SessionGraph>();
    state->session = std::make_unique<Session>(impl_->runtime_, path, options);
    auto& session = *state->session;
    require_names(session.input_names(), {"audio"}, "fcpe.onnx", "输入");
    require_names(session.output_names(), {"f0_hz"}, "fcpe.onnx", "输出");
    require_input_dtype(session, "audio", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "fcpe.onnx");
    return [state](const torch::Tensor& audio) {
        auto input = make_float_input(audio.reshape({1, -1, 1}), "fcpe audio");
        std::vector<const char*> names{"audio"}, outputs{"f0_hz"};
        auto result = run_graph(*state, names, std::span(&input, 1), outputs, "fcpe");
        auto pitch = copy_float_output(result.front(), "fcpe.f0_hz");
        return torch::where(torch::isfinite(pitch) & pitch.gt(0), pitch, torch::zeros_like(pitch));
    };
}

Network DmlBackend::open_network(const std::string& graph, const std::string& label) {
    if (impl_->info_.execution_provider != "dml")
        throw std::runtime_error(label + " 需要 DirectML 执行提供程序");
    Options options{Provider::DirectMl, impl_->adapter_index};
    if (const auto* profile = _wgetenv(L"RVC_VOCODER_ORT_PROFILE"); profile && *profile) {
        options.profile = profile;
        options.profile += fs::path("_" + label);
    }
    struct DecoderSession {
        SessionGraph graph;
        std::vector<std::string> names;
        std::string output;
    };
    auto state = std::make_shared<DecoderSession>();
    const auto bytes = std::as_bytes(std::span(graph));
    state->graph.session = std::make_unique<Session>(impl_->runtime_, bytes, options);
    state->names = state->graph.session->input_names();
    state->output = state->graph.session->output_names().at(0);
    return [state,label](const std::vector<torch::Tensor>& tensors) {
        if (tensors.size() != state->names.size()) throw std::runtime_error(label + " 输入数量不符");
        std::vector<const char*> names, outputs{state->output.c_str()};
        std::vector<InputTensor> storage;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& name = state->names[i];
            const auto& tensor = tensors[i];
            names.push_back(name.c_str());
            if (tensor.scalar_type() == torch::kHalf) storage.push_back(make_half_input(tensor));
            else if (tensor.scalar_type() == torch::kLong) storage.push_back(make_int64_input(tensor, name));
            else storage.push_back(make_float_input(tensor, name));
        }
        auto result = run_graph(state->graph, names, storage, outputs, label);
        auto& output = result.front();
        const auto type = output.info();
        if (type.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            auto view = torch::from_blob(output.data(), type.shape, torch::kHalf);
            return view.to(torch::kFloat32);
        }
        return copy_float_output(output, label);
    };
}

torch::Tensor DmlBackend::rmvpe_salience(const torch::Tensor& mel) {
    auto& impl = *impl_;
    if (!impl.rmvpe_.session) throw std::runtime_error("DirectML RMVPE 未加载");
    torch::Tensor input_mel = mel.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (!input_mel.defined() || input_mel.dim() != 3 || input_mel.size(0) != 1 ||
        input_mel.size(1) != 128) {
        throw std::runtime_error("DML RMVPE：mel 必须是 [1, 128, T] 的 CPU float32 张量");
    }
    const int64_t frames = input_mel.size(2);
    const int64_t aligned = ((frames + kRmvpeFrameAlign - 1) / kRmvpeFrameAlign) * kRmvpeFrameAlign;
    torch::Tensor padded = input_mel;
    if (aligned > frames) {
        // 官方 DML 分支：mel 帧数右补 0 到 32 的倍数再进网络（infer/rmvpe.py:541-562）。
        padded = torch::constant_pad_nd(input_mel, {0, aligned - frames}, 0.0);
    }
    std::vector<InputTensor> inputs;
    inputs.push_back(make_float_input(padded, "rmvpe mel"));
    std::vector<const char*> input_names{kRmvpeIn};
    std::vector<const char*> output_names{kRmvpeOutputName};
    auto outputs = run_graph(impl.rmvpe_, input_names, inputs, output_names, "rmvpe");
    torch::Tensor salience = copy_float_output(outputs[0], "rmvpe.salience");
    return salience.slice(1, 0, frames).contiguous();
}

torch::Tensor DmlBackend::synthesize(const torch::Tensor& phone, const torch::Tensor& phone_lengths,
                                     const torch::Tensor& pitch, const torch::Tensor& pitchf,
                                     const torch::Tensor& sid, const torch::Tensor& z_noise,
                                     const torch::Tensor& src_noise) {
    auto& impl = *impl_;
    if (impl.checkpoint_) {
        Synthesizer::InferOptions inputs;
        inputs.noise = z_noise;
        inputs.source_noise = src_noise;
        inputs.directml = &impl.checkpoint_networks_;
        return impl.checkpoint_->infer(phone, phone_lengths, pitch, pitchf, sid, inputs);
    }
    if (!impl.net_g_.session) throw std::runtime_error("DirectML net_g 未加载");
    const bool if_f0 = impl.if_f0();
    torch::Tensor phone_cpu = phone.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (!phone_cpu.defined() || phone_cpu.dim() != 3 || phone_cpu.size(0) != 1) {
        throw std::runtime_error("DML net_g：phone 必须是 [1, T, C] 的 CPU float32 张量");
    }
    const int64_t frames = phone_cpu.size(1);
    if (frames <= 0) {
        throw std::runtime_error("DML net_g：phone 帧数为 0");
    }
    torch::Tensor lengths_cpu = phone_lengths.to(torch::kCPU).contiguous().to(torch::kInt64);
    torch::Tensor sid_cpu = sid.to(torch::kCPU).contiguous().to(torch::kInt64);
    torch::Tensor noise_cpu = z_noise.to(torch::kCPU).contiguous().to(torch::kFloat32);
    torch::Tensor source_noise_cpu = src_noise.to(torch::kCPU).contiguous().to(torch::kFloat32);
    if (noise_cpu.dim() != 3 || noise_cpu.size(0) != 1 || noise_cpu.size(2) != frames) {
        throw std::runtime_error(std::format(
            "DML net_g：z_noise 必须是 [1, inter, {}]（实际元素数 {}，维度 {}）", frames,
            noise_cpu.numel(), noise_cpu.dim()));
    }
    const int64_t upsample = impl.info_.signature.upsample_rate_product;
    if (upsample <= 0) {
        throw std::runtime_error("DML net_g：meta.json 的 upsample_rate_product 非法");
    }
    if (source_noise_cpu.dim() != 3 || source_noise_cpu.size(0) != 1 ||
        source_noise_cpu.size(1) != frames * upsample || source_noise_cpu.size(2) != 1) {
        throw std::runtime_error(std::format(
            "DML net_g：src_noise 必须是 [1, {}, 1]（实际 [1, {}, {}]）", frames * upsample,
            source_noise_cpu.dim() == 3 ? source_noise_cpu.size(1) : -1,
            source_noise_cpu.dim() == 3 ? source_noise_cpu.size(2) : -1));
    }

    std::vector<InputTensor> inputs;
    std::vector<const char*> input_names;
    const auto add_float = [&](const torch::Tensor& tensor, const char* name) {
        inputs.push_back(make_float_input(tensor, name));
        input_names.push_back(name);
    };
    const auto add_int64 = [&](const torch::Tensor& tensor, const char* name) {
        inputs.push_back(make_int64_input(tensor, name));
        input_names.push_back(name);
    };
    add_float(phone_cpu, kNetGPhone);
    add_int64(lengths_cpu, kNetGPhoneLengths);
    if (if_f0) {
        torch::Tensor pitch_cpu = pitch.to(torch::kCPU).contiguous().to(torch::kInt64);
        torch::Tensor pitchf_cpu = pitchf.to(torch::kCPU).contiguous().to(torch::kFloat32);
        if (pitch_cpu.dim() != 2 || pitch_cpu.size(1) != frames) {
            throw std::runtime_error("DML net_g：pitch 必须是 [1, frames]");
        }
        if (pitchf_cpu.dim() != 2 || pitchf_cpu.size(1) != frames) {
            throw std::runtime_error("DML net_g：pitchf 必须是 [1, frames]");
        }
        add_int64(pitch_cpu, kNetGPitch);
        add_float(pitchf_cpu, kNetGPitchf);
    }
    add_int64(sid_cpu, kNetGSid);
    add_float(noise_cpu, kNetGZNoise);
    add_float(source_noise_cpu, kNetGSrcNoise);

    std::vector<const char*> output_names{kNetGOutputName};
    auto outputs = run_graph(impl.net_g_, input_names, inputs, output_names, "net_g");
    torch::Tensor audio = copy_float_output(outputs[0], "net_g.audio");
    if (audio.dim() != 3 || audio.size(0) != 1 || audio.size(1) != 1) {
        throw std::runtime_error("DML net_g：输出形状异常（期望 [1,1,N]）");
    }
    if (audio.size(2) != frames * upsample) {
        throw std::runtime_error(std::format(
            "DML net_g：输出采样数 {} != frames*upsample={}（图与模型不匹配？）", audio.size(2),
            frames * upsample));
    }
    return audio;
}

const DmlRuntimeInfo& DmlBackend::info() const { return impl_->info_; }

std::int64_t DmlBackend::upsample_rate_product() const {
    return impl_->info_.signature.upsample_rate_product;
}

}  // namespace rvc::models::dml
} // extern "C++"
