module voc.inference.service.gsv;
import std;
import gsv;
import voc.inference.service.gsv.detail.gsv_gpu_client;
#include "detail/device_policy.h"

extern "C++" {
namespace voc::inference {
namespace {
GsvGpuPrecision precision(gsv::Fp16Mode mode) {
    if (mode == gsv::Fp16Mode::On) return GsvGpuPrecision::On;
    if (mode == gsv::Fp16Mode::Off) return GsvGpuPrecision::Off;
    return GsvGpuPrecision::Auto;
}
}

struct GsvGpuSession::Impl { gpu::GsvGpuClient client; };

GsvGpuSession::GsvGpuSession() : impl_(std::make_unique<Impl>()) {}
GsvGpuSession::~GsvGpuSession() { close(); }

bool GsvGpuSession::available(const std::string& hint, std::string& error) {
    if (!impl_->client.load(hint, &error)) return false;
    if (impl_->client.available()) return true;
    error = "CUDA 设备不可用";
    return false;
}
bool GsvGpuSession::supports_preload() const { return impl_->client.supports_preload(); }
bool GsvGpuSession::supports_weights() const { return impl_->client.supports_weight_sources(); }
bool GsvGpuSession::supports_semantic() const { return impl_->client.supports_semantic_streaming(); }
bool GsvGpuSession::supports_advanced() const { return impl_->client.supports_advanced_options(); }
bool GsvGpuSession::supports_extended() const { return impl_->client.supports_extended_options(); }
bool GsvGpuSession::supports_device_policy() const { return impl_->client.supports_device_policy(); }

std::string GsvGpuSession::check_device_policy(int device_index, bool automatic_device) const {
    const auto policy = detail::map_synthesis_gpu_device_policy(device_index, automatic_device,
                                                                impl_->client.supports_device_policy());
    if (policy.ok) return {};
    // 纯头不包含 std，编号/文案在这里（模块内已有 import std）格式化。
    if (policy.error == detail::GsvGpuDevicePolicyError::InvalidDeviceIndex)
        return std::format("CUDA 设备编号 {} 无效（允许 0..{}）", policy.invalid_index,
                           detail::kGsvMaxCudaDeviceIndex);
    return policy.message != nullptr ? std::string(policy.message) : std::string("GPU 设备策略不可用");
}

int GsvGpuSession::actual_device() const { return impl_->client.actual_device(handle_); }

bool GsvGpuSession::open() {
    if (!handle_) handle_ = impl_->client.create();
    return handle_ != nullptr;
}
void GsvGpuSession::close() {
    if (handle_) impl_->client.destroy(std::exchange(handle_, nullptr));
}
int GsvGpuSession::preload(const gsv::Request& source, const gsv::WeightSources& weights,
                            const GsvSynthesisCallbacks& callbacks) {
    // 预加载与实际合成必须使用同一设备策略（R14）；旧插件没有策略入口时保持旧自动语义。
    if (impl_->client.supports_device_policy() &&
        !impl_->client.set_device_policy(handle_, source.device_index, source.automatic_device))
        return -2;
    if (!impl_->client.set_frontend(handle_, source.data_dir)) return -2;
    const GsvGpuWeights overrides{weights.gpt.c_str(), weights.sovits.c_str(), weights.sovits_base.c_str()};
    return impl_->client.load_weights(handle_, source.models_dir.c_str(), precision(source.fp16),
                                               &overrides, callbacks.log, callbacks.user);
}
int GsvGpuSession::run(const gsv::Request& source, const gsv::WeightSources& sources, bool fragment,
                        bool streaming, const GsvSynthesisCallbacks& callbacks) {
    if (impl_->client.supports_device_policy() &&
        !impl_->client.set_device_policy(handle_, source.device_index, source.automatic_device))
        return -2;
    if (!impl_->client.set_frontend(handle_, source.data_dir)) return -2;
    GsvGpuRequest request{};
    request.models_dir = source.models_dir.c_str();
    request.ref_wav = source.ref_wav.c_str();
    request.ref_text = source.ref_text.c_str();
    request.text = source.text.c_str();
    request.ref_lang = source.ref_lang.c_str();
    request.text_lang = source.text_lang.c_str();
    request.split_method = source.split_method.c_str();
    request.out_wav = source.out_wav.c_str();
    request.speed = source.speed;
    request.seed = source.seed;
    request.top_k = source.top_k;
    GsvGpuOptions options;
    options.top_p = source.top_p;
    options.temperature = source.temperature;
    options.repetition_penalty = source.repetition_penalty;
    options.fragment_interval = source.fragment_interval;
    options.sample_steps = source.sample_steps;
    options.cfg_rate = source.cfg_rate;
    options.precision = precision(source.fp16);
    const GsvGpuWeights weights{sources.gpt.c_str(), sources.sovits.c_str(),
                                sources.sovits_base.c_str()};
    GsvGpuAdvancedOptions advanced;
    advanced.batch_size = source.batch_size;
    advanced.batch_threshold = source.batch_threshold;
    advanced.split_bucket = source.split_bucket;
    advanced.return_fragment = fragment;
    advanced.cache_dit_mode = source.cache_dit.mode.c_str();
    advanced.cache_dit_front_blocks = source.cache_dit.front_blocks.value_or(-1);
    advanced.cache_dit_threshold = source.cache_dit.threshold;
    advanced.cache_dit_warmup = source.cache_dit.warmup;
    advanced.cache_dit_downsample = source.cache_dit.downsample;
    advanced.use_flash_attention = source.use_flash_attention;
    advanced.use_cuda_graph = source.use_cuda_graph;
    advanced.chunk = callbacks.chunk;
    if (streaming) advanced.audio = callbacks.audio;
    auto& client = impl_->client;
    return client.run(handle_, request, options, sources == gsv::WeightSources{} ? nullptr : &weights,
        client.supports_advanced_options() ? &advanced : nullptr, streaming,
        callbacks.log, callbacks.progress, callbacks.cancelled, callbacks.user);
}
}
}
