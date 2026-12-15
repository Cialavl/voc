module voc.inference.service.gsv.cpu_session;
import std;
import gsv;
import gsv.cache;
import voc.compute.gsv.synthesis_service;
#include "detail/contract_adapter.h"

namespace voc::inference {
GsvCpuCache GsvCpuSession::cache_for(const ::voc::compute::gsv::Request& request,
                                     const ::voc::compute::gsv::WeightSources& weights) const {
    const auto model_request = detail::to_model(request);
    const auto model_weights = detail::to_model(weights);
    const bool loaded = runner_.loaded();
    const bool ready = runner_.reference_ready();
    const bool reusable = loaded && loaded_ == gsv::model_key(model_request, model_weights);
    const bool reuse_reference = reusable && ready && reference_ == gsv::reference_key(model_request);
    return {reuse_reference ? GsvCpuPhase::Generate :
            reusable ? GsvCpuPhase::Reference : GsvCpuPhase::Load, loaded, ready};
}

bool GsvCpuSession::start(const ::voc::compute::gsv::Request& request,
                          const ::voc::compute::gsv::WeightSources& weights, GsvCpuMode mode) {
    if (busy()) return false;
    const auto next = cache_for(request, weights).next;
    request_ = request;
    weights_ = weights;
    mode_ = mode;
    preload_ = cancelled_ = false;
    return launch(next);
}

bool GsvCpuSession::preload(const ::voc::compute::gsv::Request& request,
                            const ::voc::compute::gsv::WeightSources& weights) {
    if (busy()) return false;
    request_ = request;
    weights_ = weights;
    preload_ = true;
    cancelled_ = false;
    return launch(GsvCpuPhase::Load);
}

bool GsvCpuSession::launch(GsvCpuPhase phase) {
    const auto model_request = detail::to_model(request_);
    const auto model_weights = detail::to_model(weights_);
    bool started = false;
    switch (phase) {
    case GsvCpuPhase::Load:
        loading_ = gsv::model_key(model_request, model_weights);
        started = runner_.load_with_weights(model_request, model_weights);
        break;
    case GsvCpuPhase::Reference:
        reference_.reset();
        preparing_ = gsv::reference_key(model_request);
        started = runner_.prepare_reference(model_request);
        break;
    case GsvCpuPhase::Generate:
        switch (mode_) {
        case GsvCpuMode::Complete: started = runner_.start(model_request); break;
        case GsvCpuMode::Fragment: started = runner_.start_fragment(model_request); break;
        case GsvCpuMode::Semantic: started = runner_.start_stream(model_request, true); break;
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
    std::vector<::voc::compute::gsv::Event> contract_events;
    contract_events.reserve(events.size());
    for (auto& event : events) contract_events.push_back(detail::to_contract(std::move(event)));
    GsvCpuUpdate update{*phase_, mode_, std::move(contract_events)};
    auto& event = update.events.back();
    if (event.kind != ::voc::compute::gsv::Event::Kind::Finished) return update;

    phase_.reset();
    std::optional<GsvCpuPhase> next;
    if (update.phase == GsvCpuPhase::Generate) {
        update.result = detail::to_contract(runner_.result());
    } else if (event.ok && update.phase == GsvCpuPhase::Load) {
        loaded_ = std::move(loading_);
        reference_.reset();
        if (!preload_) next = GsvCpuPhase::Reference;
    } else if (event.ok) {
        reference_ = std::move(preparing_);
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
