import std;
import voc.inference.longcat;
import voc.inference.longcat.assets;
import voc.inference.longcat.detail;
import voc.longcat.profile;
import tvlib.runtime;

// 真实模型适配器：把 tvlib::Engine 的阻塞计算、回调和错误翻译为项目服务契约。
// 本文件是 LongCat 推理链路中唯一 import tvlib.runtime 的项目代码。

namespace voc::inference::longcat::detail {
namespace {

constexpr const char* kBackendName = "longcat-tvlib-cpu";

LogLevel to_log_level(tvlib::Level level) {
    switch (level) {
    case tvlib::Level::Info:
        return LogLevel::Info;
    case tvlib::Level::Stage:
        return LogLevel::Stage;
    case tvlib::Level::Step:
        return LogLevel::Step;
    case tvlib::Level::Warning:
        return LogLevel::Warning;
    case tvlib::Level::Error:
        return LogLevel::Error;
    case tvlib::Level::Success:
        return LogLevel::Success;
    }
    return LogLevel::Info;
}

Stage to_stage(tvlib::Stage stage) {
    switch (stage) {
    case tvlib::Stage::Idle:
        return Stage::Idle;
    case tvlib::Stage::Loading:
        return Stage::Loading;
    case tvlib::Stage::Encoding:
        return Stage::Encoding;
    case tvlib::Stage::LoadingDit:
        return Stage::LoadingDit;
    case tvlib::Stage::Sampling:
        return Stage::Sampling;
    case tvlib::Stage::Decoding:
        return Stage::Decoding;
    case tvlib::Stage::Saving:
        return Stage::Saving;
    case tvlib::Stage::Done:
        return Stage::Done;
    case tvlib::Stage::Failed:
        return Stage::Failed;
    case tvlib::Stage::Cancelled:
        return Stage::Cancelled;
    }
    return Stage::Idle;
}

tvlib::Events make_events(const UpdateSink& sink) {
    tvlib::Events events;
    events.log = [sink](tvlib::Level level, std::string_view line) {
        sink(Update{LogEntry{to_log_level(level), std::string(line)}});
    };
    events.stage = [sink](tvlib::Stage stage) { sink(Update{StageChanged{to_stage(stage)}}); };
    events.step = [sink](int step, int total, double seconds) {
        sink(Update{StepCompleted{step, total, seconds}});
    };
    events.plan = [sink](int chunks, double total_seconds) { sink(Update{PlanReady{chunks, total_seconds}}); };
    events.chunk = [sink](int index, int count, double seconds) {
        sink(Update{ChunkStarted{index, count, seconds}});
    };
    events.saved = [sink](std::string_view wav, double seconds) {
        sink(Update{SavedFile{std::string(wav), seconds}});
    };
    return events;
}

class TvlibBackend final : public Backend {
public:
    LoadResult load(const LoadRequest& request, const UpdateSink& sink, std::stop_token stop) override {
        LoadResult result;
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackendName};
        try {
            // 先按与工作台共用的纯规则检查参考资产（审查 R12）：此处能给出比 Torch 加载异常更具体的
            // “缺 profile.pt / source.txt 为空”等原因，且不会先卸载掉当前可用模型。
            const auto assessment =
                voc::longcat::profile::assess_voice_assets(assets::inspect_voice_assets(request.voice_dir));
            if (!assessment.can_synthesize) {
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::ModelLoadFailed, "音色包不可用：" + assessment.synthesize_hint};
                return result;
            }
            if (request.discard_previous) engine_.unload();
            const auto events = make_events(sink);
            const tvlib::Status status =
                engine_.load(request.models_dir, request.voice_dir, events, stop, request.encoder);
            if (status.ok) {
                result.outcome = Outcome::Succeeded;
                result.error = Error{};
            } else if (status.cancelled) {
                result.outcome = Outcome::Cancelled;
                result.error = Error{ErrorKind::Cancelled, status.error.empty() ? "已取消" : status.error};
                engine_.unload();
            } else {
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::ModelLoadFailed, status.error.empty() ? "加载失败" : status.error};
                engine_.unload();
            }
        } catch (const std::exception& e) {
            engine_.unload();
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::ModelLoadFailed, e.what()};
        } catch (...) {
            engine_.unload();
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::ModelLoadFailed, "未知异常"};
        }
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackendName};
        return result;
    }

    SynthesisResult synthesize(const SynthesisRequest& request, const UpdateSink& sink,
                               std::stop_token stop) override {
        SynthesisResult result;
        result.output_path = request.output_path;
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackendName};
        try {
            tvlib::Request req;
            req.models_dir = request.models_dir;
            req.voice_dir = request.voice_dir;
            req.text = request.text;
            req.out_wav = request.output_path;
            req.encoder = request.encoder;
            req.steps = request.steps;
            req.guidance = request.guidance;
            req.use_apg = request.use_apg;
            const auto events = make_events(sink);
            const tvlib::Result outcome = engine_.generate(req, events, stop);
            if (outcome.ok) {
                result.outcome = Outcome::Succeeded;
                result.output_path = outcome.out_wav.empty() ? request.output_path : outcome.out_wav;
                result.audio_seconds = outcome.seconds;
                result.error = Error{};
            } else if (outcome.cancelled) {
                result.outcome = Outcome::Cancelled;
                result.output_path = outcome.out_wav;
                result.error = Error{ErrorKind::Cancelled, outcome.error.empty() ? "已取消" : outcome.error};
            } else {
                result.outcome = Outcome::Failed;
                result.output_path = outcome.out_wav;
                result.error = Error{ErrorKind::SynthesisFailed,
                                     outcome.error.empty() ? "引擎返回错误，请查看运行日志。" : outcome.error};
            }
        } catch (const std::exception& e) {
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::SynthesisFailed, e.what()};
        } catch (...) {
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::SynthesisFailed, "未知异常"};
        }
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackendName};
        return result;
    }

    void unload() override { engine_.unload(); }

private:
    tvlib::Engine engine_;
};

} // namespace

std::unique_ptr<Backend> make_backend() { return std::make_unique<TvlibBackend>(); }

} // namespace voc::inference::longcat::detail

namespace voc::inference::longcat {

double estimate_seconds(std::string_view text, double max_seconds) {
    return tvlib::estimate_seconds(text, max_seconds);
}

} // namespace voc::inference::longcat
