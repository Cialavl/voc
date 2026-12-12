module voc.inference.service.gsv.synthesis_session;
import std;
import gsv;
import voc.inference.service.gsv;
import voc.tasks.tasks;

namespace voc::inference {
namespace {

gsv::Stage cuda_stage(int stage) {
    switch (stage) {
    case 0: return gsv::Stage::Loading;
    case 1: return gsv::Stage::PreparingReference;
    case 2: return gsv::Stage::Synthesizing;
    case 3: return gsv::Stage::Saving;
    case 4: return gsv::Stage::Done;
    case 5: return gsv::Stage::Failed;
    case 6: return gsv::Stage::Cancelled;
    default: return gsv::Stage::Idle;
    }
}

gsv::Level cuda_log_level(int level) {
    switch (level) {
    case 1: return gsv::Level::Stage;
    case 3: return gsv::Level::Warning;
    case 4: return gsv::Level::Error;
    case 5: return gsv::Level::Success;
    default: return gsv::Level::Info;
    }
}

struct CudaTask {
    CudaTask(std::stop_token token, std::mutex& mutex, GsvCudaUpdate& update)
        : stop(token), mutex(mutex), update(update) {}

    void publish(gsv::Event event) {
        const std::lock_guard lock(mutex);
        if (event.kind == gsv::Event::Kind::Log && event.level == gsv::Level::Error)
            error = event.text;
        update.events.push_back(std::move(event));
    }

    GsvSynthesisCallbacks callbacks() {
        return {
            [](void* user, int level, const char* text) {
                static_cast<CudaTask*>(user)->publish(
                    {.kind = gsv::Event::Kind::Log, .level = cuda_log_level(level), .text = text ? text : ""});
            },
            [](void* user, int stage, int percent) {
                auto& task = *static_cast<CudaTask*>(user);
                const std::lock_guard lock(task.mutex);
                task.update.percent = percent;
                task.update.events.push_back({.kind = gsv::Event::Kind::Stage, .stage = cuda_stage(stage)});
            },
            [](void* user) { return static_cast<CudaTask*>(user)->stop.stop_requested() ? 1 : 0; },
            [](void* user, int index, int count, double seconds) {
                static_cast<CudaTask*>(user)->publish(
                    {.kind = gsv::Event::Kind::Chunk, .chunk_index = index, .chunk_count = count, .seconds = seconds});
            },
            [](void* user, const std::int16_t* pcm, std::uint64_t count, int sample_rate, int last) {
                gsv::Event event{.kind = gsv::Event::Kind::Audio, .sample_rate = sample_rate, .last = last != 0};
                if (pcm && count) event.samples.assign(pcm, pcm + count);
                static_cast<CudaTask*>(user)->publish(std::move(event));
            },
            this
        };
    }

    const std::stop_token stop;
    std::mutex& mutex;
    GsvCudaUpdate& update;
    std::string error;
};

} // namespace

struct GsvSynthesisSession::Impl {
    GsvCpuSession cpu;
    GsvGpuSession gpu;
    bool cuda_active = false;
    std::mutex mutex;
    GsvCudaUpdate update;
    tasks::Lane lane;
};

GsvSynthesisSession::GsvSynthesisSession() : impl_(std::make_unique<Impl>()) {}
GsvSynthesisSession::~GsvSynthesisSession() { close(); }

bool GsvSynthesisSession::probe(const std::string& hint, std::string& error) {
    GsvGpuSession session;
    return session.available(hint, error);
}

GsvStart GsvSynthesisSession::submit(gsv::Request request, gsv::WeightSources weights, GsvCpuMode mode,
                                    const std::string& hint) {
    return start(std::move(request), std::move(weights), mode, hint, false);
}

GsvStart GsvSynthesisSession::preload(gsv::Request request, gsv::WeightSources weights, const std::string& hint) {
    return start(std::move(request), std::move(weights), GsvCpuMode::Complete, hint, true);
}

GsvStart GsvSynthesisSession::start(gsv::Request request, gsv::WeightSources weights, GsvCpuMode mode,
                                   const std::string& hint, bool preload) {
    if (!impl_ || busy()) return {};
    auto& impl = *impl_;
    GsvStart result;
    if (request.use_cuda) {
        if (!impl.gpu.available(hint, result.detail))
            result.fallback = preload ? GsvFallback::Preload : GsvFallback::Unavailable;
        else if (preload && !impl.gpu.supports_preload())
            result.fallback = GsvFallback::Preload;
        else if (!preload && weights != gsv::WeightSources{} && !impl.gpu.supports_weights())
            result.fallback = GsvFallback::Weights;
        else if (mode == GsvCpuMode::Semantic && !impl.gpu.supports_semantic())
            result.fallback = GsvFallback::Semantic;
        else if (!preload && !impl.gpu.supports_advanced() &&
                 (mode == GsvCpuMode::Fragment || request.batch_size > 1 || request.cache_dit.mode != "off" ||
                  !request.use_flash_attention))
            result.fallback = GsvFallback::Advanced;
        else if (!impl.gpu.open()) {
            result.fallback = GsvFallback::Session;
            if (preload) return result;
        }
        if (result.fallback == GsvFallback::None) {
            result.device = GsvDevice::Cuda;
            result.advanced = impl.gpu.supports_advanced();
            result.extended = impl.gpu.supports_extended();
            impl.update = {};
            impl.lane.submit([&impl, request = std::move(request), weights = std::move(weights), mode, preload]
                (std::stop_token stop) {
                CudaTask task{stop, impl.mutex, impl.update};
                int status = 1;
                try {
                    if (!stop.stop_requested()) {
                        status = preload ? impl.gpu.preload(request, weights, task.callbacks()) :
                            impl.gpu.run(request, weights, mode == GsvCpuMode::Fragment,
                                         mode == GsvCpuMode::Semantic, task.callbacks());
                    }
                } catch (const std::exception& error) {
                    task.error = error.what();
                    status = -1;
                } catch (...) {
                    status = -1;
                }
                const bool cancelled = status == 1 || (preload && stop.stop_requested() && status == 0);
                const std::lock_guard lock(impl.mutex);
                impl.update.result = gsv::Result{.ok = status == 0 && !cancelled, .cancelled = cancelled,
                    .error = std::move(task.error), .out_wav = preload ? std::string{} : request.out_wav};
            });
            impl.cuda_active = true;
            result.started = true;
            return result;
        }
    }
    request.use_cuda = false;
    result.cache = impl.cpu.cache_for(request, weights);
    result.started = preload ? impl.cpu.preload(request, weights) : impl.cpu.start(request, weights, mode);
    return result;
}

std::optional<GsvCpuUpdate> GsvSynthesisSession::poll_cpu() {
    return impl_ ? impl_->cpu.poll() : std::nullopt;
}

std::optional<GsvCudaUpdate> GsvSynthesisSession::poll_cuda() {
    if (!cuda_active()) return std::nullopt;
    const std::lock_guard lock(impl_->mutex);
    auto& update = impl_->update;
    if (update.events.empty() && !update.result) return std::nullopt;
    if (update.result) impl_->cuda_active = false;
    return std::exchange(update, {});
}

bool GsvSynthesisSession::busy() const { return impl_ && (impl_->cuda_active || impl_->cpu.busy()); }
bool GsvSynthesisSession::cuda_active() const { return impl_ && impl_->cuda_active; }

void GsvSynthesisSession::cancel() {
    if (!impl_) return;
    if (impl_->cuda_active) impl_->lane.cancel();
    else impl_->cpu.cancel();
}

void GsvSynthesisSession::close() {
    cancel();
    impl_.reset();
}

}
