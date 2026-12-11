module voc.inference.service.gsv.cpu_session;
import std;
import gsv;

namespace voc::inference {
namespace {
std::array<std::string, 3> reference_key(const gsv::Request& request) {
    return {request.ref_wav, request.ref_lang, request.ref_text};
}
}

GsvCpuCache GsvCpuSession::cache_for(const gsv::Request& request, const gsv::WeightSources& weights) const {
    const bool loaded = runner_.loaded();
    const bool ready = runner_.reference_ready();
    const bool reusable = loaded && loaded_models_ == request.models_dir &&
                          loaded_cuda_ == request.use_cuda && loaded_weights_ == weights;
    const bool reuse_reference = reusable && ready && reference_ == reference_key(request);
    return {reuse_reference ? GsvCpuPhase::Generate :
            reusable ? GsvCpuPhase::Reference : GsvCpuPhase::Load, loaded, ready};
}

bool GsvCpuSession::start(const gsv::Request& request, const gsv::WeightSources& weights, GsvCpuMode mode) {
    if (busy()) return false;
    const auto next = cache_for(request, weights).next;
    request_ = request;
    weights_ = weights;
    mode_ = mode;
    preload_ = cancelled_ = false;
    return launch(next);
}

bool GsvCpuSession::preload(const gsv::Request& request, const gsv::WeightSources& weights) {
    if (busy()) return false;
    request_ = request;
    weights_ = weights;
    preload_ = true;
    cancelled_ = false;
    return launch(GsvCpuPhase::Load);
}

bool GsvCpuSession::launch(GsvCpuPhase phase) {
    bool started = false;
    switch (phase) {
    case GsvCpuPhase::Load:
        started = runner_.load_with_weights(request_, weights_);
        break;
    case GsvCpuPhase::Reference:
        reference_.reset();
        started = runner_.prepare_reference(request_);
        break;
    case GsvCpuPhase::Generate:
        switch (mode_) {
        case GsvCpuMode::Complete: started = runner_.start(request_); break;
        case GsvCpuMode::Fragment: started = runner_.start_fragment(request_); break;
        case GsvCpuMode::Semantic: started = runner_.start_stream(request_, true); break;
        }
        break;
    }
    if (started) phase_ = phase;
    return started;
}

std::optional<GsvCpuUpdate> GsvCpuSession::poll() {
    if (!phase_) return std::nullopt;
    auto events = runner_.drain();
    if (events.empty()) return std::nullopt;
    GsvCpuUpdate update{*phase_, mode_, std::move(events)};
    auto& event = update.events.back();
    if (event.kind != gsv::Event::Kind::Finished) return update;

    phase_.reset();
    std::optional<GsvCpuPhase> next;
    if (update.phase == GsvCpuPhase::Generate) {
        update.result = runner_.result();
    } else if (event.ok && update.phase == GsvCpuPhase::Load) {
        loaded_models_ = request_.models_dir;
        loaded_weights_ = weights_;
        loaded_cuda_ = request_.use_cuda;
        reference_.reset();
        if (!preload_) next = GsvCpuPhase::Reference;
    } else if (event.ok) {
        reference_ = reference_key(request_);
        next = GsvCpuPhase::Generate;
    }
    if (cancelled_ || event.cancelled) {
        event.ok = false;
        event.cancelled = true;
        next.reset();
    }
    if (next) update.advance_failed = !launch(*next);
    return update;
}

void GsvCpuSession::cancel() {
    if (!busy()) return;
    cancelled_ = true;
    runner_.cancel();
}
}
