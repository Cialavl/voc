module voc.inference.service.gsv;
import std;
import gsv;
import voc.inference.service.gsv.detail.gsv_gpu_client;

extern "C++" {
namespace voc::inference {
namespace {
GsvGpuPrecision precision(gsv::Fp16Mode mode) {
    if (mode == gsv::Fp16Mode::On) return GsvGpuPrecision::On;
    if (mode == gsv::Fp16Mode::Off) return GsvGpuPrecision::Off;
    return GsvGpuPrecision::Auto;
}
}

GsvGpuSession::~GsvGpuSession() { close(); }

bool GsvGpuSession::open() {
    if (!handle_) handle_ = gpu::gsv_gpu_client().create();
    return handle_ != nullptr;
}
void GsvGpuSession::close() {
    if (handle_) gpu::gsv_gpu_client().destroy(std::exchange(handle_, nullptr));
}
int GsvGpuSession::preload(const gsv::Request& source, const gsv::WeightSources& weights,
                            const GsvSynthesisCallbacks& callbacks) {
    const GsvGpuWeights overrides{weights.gpt.c_str(), weights.sovits.c_str(), weights.sovits_base.c_str()};
    return gpu::gsv_gpu_client().load_weights(handle_, source.models_dir.c_str(), precision(source.fp16),
                                               &overrides, callbacks.log, callbacks.user);
}
int GsvGpuSession::run(const gsv::Request& source, const gsv::WeightSources& sources, bool fragment,
                        bool streaming, const GsvSynthesisCallbacks& callbacks) {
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
    auto& client = gpu::gsv_gpu_client();
    return client.run(handle_, request, options, sources == gsv::WeightSources{} ? nullptr : &weights,
        client.supports_advanced_options() ? &advanced : nullptr, streaming,
        callbacks.log, callbacks.progress, callbacks.cancelled, callbacks.user);
}
}
}
