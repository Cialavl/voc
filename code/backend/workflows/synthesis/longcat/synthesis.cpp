module voc.synthesis.longcat;
import std;
import voc.inference.longcat;

namespace voc::synthesis::longcat {
namespace {

using namespace inference::longcat;

SynthesisResult failure_result(const SynthesisRequest& request, Error error) {
    SynthesisResult result;
    result.outcome = error.kind == ErrorKind::Cancelled ? Outcome::Cancelled : Outcome::Failed;
    result.error = std::move(error);
    result.output_path = request.output_path;
    result.execution = ExecutionInfo{request.device, Device::Cpu, "longcat-tvlib-cpu"};
    return result;
}

} // namespace

SynthesisResult synthesize_file(const SynthesisRequest& request, const ProgressCallback& on_update,
                                std::stop_token stop) {
    if (stop.stop_requested()) return failure_result(request, Error{ErrorKind::Cancelled, "已取消"});

    LongCatSession session;
    LoadRequest load_request;
    load_request.models_dir = request.models_dir;
    load_request.voice_dir = request.voice_dir;
    load_request.encoder = request.encoder;
    load_request.device = request.device;
    if (auto accepted = session.load(std::move(load_request)); !accepted) {
        return failure_result(request, accepted.error());
    }

    bool loaded = false;
    while (!loaded) {
        if (stop.stop_requested()) session.cancel();
        for (const auto& update : session.drain()) {
            if (on_update) on_update(update);
            if (const auto* finished = std::get_if<LoadFinished>(&update)) {
                if (finished->result.outcome == Outcome::Succeeded) {
                    loaded = true;
                    continue;
                }
                SynthesisResult result;
                result.outcome = finished->result.outcome;
                result.error = finished->result.error;
                result.output_path = request.output_path;
                result.execution = finished->result.execution;
                return result;
            }
        }
        if (!loaded) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (stop.stop_requested()) return failure_result(request, Error{ErrorKind::Cancelled, "已取消"});
    if (auto accepted = session.synthesize(request); !accepted) {
        return failure_result(request, accepted.error());
    }
    for (;;) {
        if (stop.stop_requested()) session.cancel();
        for (const auto& update : session.drain()) {
            if (on_update) on_update(update);
            if (const auto* finished = std::get_if<SynthesisFinished>(&update)) return finished->result;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

} // namespace voc::synthesis::longcat
