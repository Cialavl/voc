import std;
import voc.inference.longcat;
import voc.inference.longcat.assets;
import voc.inference.longcat.detail;
import voc.longcat.profile;

// LongCat 服务核心的轻量 CLI 检查：链接 voc_longcat_service_core + 本文件的 fake backend，
// 不链接 tvlib/Torch，覆盖会话状态、强类型事件、取消、错误透传、释放和析构汇合。

namespace {

using namespace voc::inference::longcat;
using namespace voc::longcat::profile;   // 音色包资产判定纯契约（audio 层）

constexpr const char* kModels = "fake-models";
constexpr const char* kVoice = "fake-voice";
constexpr const char* kEncoder = "vae_encoder.pt";
constexpr const char* kOutput = "fake-output.wav";
constexpr const char* kBackend = "fake-backend";

struct FakeState {
    std::mutex mutex;
    std::condition_variable changed;
    int load_calls = 0;
    int synth_calls = 0;
    int unload_calls = 0;
    bool block_load = false;
    bool block_synth = false;
    bool entered_load = false;
    bool entered_synth = false;
    bool cancel_seen_load = false;
    bool cancel_seen_synth = false;
    bool fail_load = false;
    std::string load_error = "fake load failed";
    bool fail_synth = false;
    std::string synth_error = "fake synth failed";
    bool last_load_discard = false;   // 最近一次 load 是否带 discard_previous（资产内容变化时必须为真）
};

FakeState& fake_state() {
    static FakeState state;
    return state;
}

void reset_fake() {
    auto& state = fake_state();
    std::lock_guard lock(state.mutex);
    state.load_calls = 0;
    state.synth_calls = 0;
    state.unload_calls = 0;
    state.block_load = false;
    state.block_synth = false;
    state.entered_load = false;
    state.entered_synth = false;
    state.cancel_seen_load = false;
    state.cancel_seen_synth = false;
    state.fail_load = false;
    state.fail_synth = false;
    state.last_load_discard = false;
    state.load_error = "fake load failed";
    state.synth_error = "fake synth failed";
}

class FakeBackend final : public detail::Backend {
public:
    LoadResult load(const LoadRequest& request, const detail::UpdateSink& sink, std::stop_token stop) override {
        LoadResult result;
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackend};
        bool cancelled = false;
        bool failed = false;
        std::string error;
        {
            auto& state = fake_state();
            std::unique_lock lock(state.mutex);
            ++state.load_calls;
            state.last_load_discard = request.discard_previous;
            state.entered_load = true;
            state.changed.notify_all();
            while (state.block_load && !stop.stop_requested())
                state.changed.wait_for(lock, std::chrono::milliseconds(1));
            if (stop.stop_requested()) {
                state.cancel_seen_load = true;
                cancelled = true;
            } else if (state.fail_load) {
                failed = true;
                error = state.load_error;
            }
        }
        if (cancelled) {
            sink(Update{StageChanged{Stage::Cancelled}});
            result.outcome = Outcome::Cancelled;
            result.error = Error{ErrorKind::Cancelled, "已取消"};
            return result;
        }
        sink(Update{LogEntry{LogLevel::Info, "fake backend load"}});
        sink(Update{StageChanged{Stage::Loading}});
        if (failed) {
            sink(Update{StageChanged{Stage::Failed}});
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::ModelLoadFailed, std::move(error)};
            return result;
        }
        sink(Update{StageChanged{Stage::Idle}});
        result.outcome = Outcome::Succeeded;
        return result;
    }

    SynthesisResult synthesize(const SynthesisRequest& request, const detail::UpdateSink& sink,
                               std::stop_token stop) override {
        SynthesisResult result;
        result.output_path = request.output_path;
        result.execution = ExecutionInfo{request.device, Device::Cpu, kBackend};
        bool cancelled = false;
        bool failed = false;
        std::string error;
        {
            auto& state = fake_state();
            std::unique_lock lock(state.mutex);
            ++state.synth_calls;
            state.entered_synth = true;
            state.changed.notify_all();
            while (state.block_synth && !stop.stop_requested())
                state.changed.wait_for(lock, std::chrono::milliseconds(1));
            if (stop.stop_requested()) {
                state.cancel_seen_synth = true;
                cancelled = true;
            } else if (state.fail_synth) {
                failed = true;
                error = state.synth_error;
            }
        }
        if (cancelled) {
            sink(Update{StageChanged{Stage::Cancelled}});
            result.outcome = Outcome::Cancelled;
            result.error = Error{ErrorKind::Cancelled, "已取消"};
            return result;
        }
        sink(Update{LogEntry{LogLevel::Info, "fake backend synthesize"}});
        sink(Update{PlanReady{1, 1.25}});
        sink(Update{ChunkStarted{1, 1, 1.25}});
        sink(Update{StepCompleted{1, 1, 0.10}});
        if (failed) {
            sink(Update{StageChanged{Stage::Failed}});
            result.outcome = Outcome::Failed;
            result.error = Error{ErrorKind::SynthesisFailed, std::move(error)};
            return result;
        }
        sink(Update{StageChanged{Stage::Saving}});
        sink(Update{SavedFile{request.output_path, 1.25}});
        sink(Update{StageChanged{Stage::Done}});
        result.outcome = Outcome::Succeeded;
        result.audio_seconds = 1.25;
        return result;
    }

    void unload() override {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        ++state.unload_calls;
    }
};

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

template<class Predicate>
bool wait_until(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return predicate();
}

LoadRequest load_request(Device device = Device::Auto, bool discard_previous = false) {
    LoadRequest request;
    request.models_dir = kModels;
    request.voice_dir = kVoice;
    request.encoder = kEncoder;
    request.device = device;
    request.discard_previous = discard_previous;
    return request;
}

SynthesisRequest synthesis_request(Device device = Device::Auto) {
    SynthesisRequest request;
    request.models_dir = kModels;
    request.voice_dir = kVoice;
    request.encoder = kEncoder;
    request.text = "测试台词";
    request.output_path = kOutput;
    request.steps = 8;
    request.guidance = 3.0f;
    request.use_apg = true;
    request.device = device;
    return request;
}

template<class Predicate>
std::vector<Update> wait_updates(LongCatSession& session, Predicate done) {
    std::vector<Update> all;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        for (auto& update : session.drain()) {
            const bool finished = done(update);
            all.push_back(std::move(update));
            if (finished) return all;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("timeout waiting for LongCat service update");
}

std::vector<Update> wait_load(LongCatSession& session) {
    return wait_updates(session, [](const Update& update) { return std::holds_alternative<LoadFinished>(update); });
}

std::vector<Update> wait_synthesis(LongCatSession& session) {
    return wait_updates(session, [](const Update& update) {
        return std::holds_alternative<SynthesisFinished>(update);
    });
}

void wait_idle(LongCatSession& session) {
    require(wait_until([&] { return !session.snapshot().busy; }), "session stayed busy");
}

template<class T>
const T* find_update(const std::vector<Update>& updates) {
    for (const auto& update : updates) {
        if (const auto* item = std::get_if<T>(&update)) return item;
    }
    return nullptr;
}

int index_of(const std::vector<Update>& updates, auto&& predicate) {
    for (std::size_t i = 0; i < updates.size(); ++i)
        if (predicate(updates[i])) return static_cast<int>(i);
    return -1;
}

void load_successfully(LongCatSession& session) {
    require(session.load(load_request()).has_value(), "valid load should be accepted");
    const auto updates = wait_load(session);
    const auto* finished = find_update<LoadFinished>(updates);
    require(finished != nullptr, "missing LoadFinished update");
    require(finished->result.outcome == Outcome::Succeeded, "valid load should succeed");
    require(finished->result.error.kind == ErrorKind::None, "successful load should have no error");
    wait_idle(session);
}

void check_idle_device_and_submission_errors() {
    reset_fake();
    LongCatSession session;
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Idle, "new session must be idle");
        require(!snapshot.busy && !snapshot.loaded, "new session must not be busy/loaded");
        require(session.drain().empty(), "new session must have no updates");
    }
    {
        auto rejected = session.load(load_request(Device::Cuda));
        require(!rejected.has_value(), "explicit CUDA load must be rejected");
        require(rejected.error().kind == ErrorKind::DeviceUnavailable, "CUDA error kind mismatch");
        require(rejected.error().message.find("CPU") != std::string::npos, "CUDA error should explain CPU-only support");
    }
    {
        auto rejected = session.synthesize(synthesis_request());
        require(!rejected.has_value(), "synthesize before load must be rejected");
        require(rejected.error().kind == ErrorKind::NotLoaded, "synthesize before load error kind mismatch");
    }
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Idle && !snapshot.busy && !snapshot.loaded,
                "rejected submissions must not change session state");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().load_calls == 0 && fake_state().synth_calls == 0,
                "rejected submissions must not invoke the backend");
    }
    std::println("[ok] idle, explicit CUDA rejection, not-loaded rejection");
}

void check_load_and_reuse() {
    reset_fake();
    LongCatSession session;
    require(session.load(load_request()).has_value(), "load should be accepted");
    const auto load_updates = wait_load(session);
    require(find_update<LogEntry>(load_updates) != nullptr, "load log update missing");
    require(find_update<StageChanged>(load_updates) != nullptr, "load stage update missing");
    {
        const auto* finished = find_update<LoadFinished>(load_updates);
        require(finished != nullptr, "LoadFinished missing");
        require(finished->result.outcome == Outcome::Succeeded, "load should succeed");
        require(finished->result.execution.requested == Device::Auto, "requested device mismatch");
        require(finished->result.execution.actual == Device::Cpu, "actual device mismatch");
        require(finished->result.execution.backend == kBackend, "backend identity mismatch");
    }
    wait_idle(session);
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Ready, "session should be ready after load");
        require(snapshot.loaded && !snapshot.busy, "loaded snapshot flags wrong");
        require(snapshot.models_dir == kModels && snapshot.voice_dir == kVoice && snapshot.encoder == kEncoder,
                "loaded identity mismatch");
        require(snapshot.actual_device == Device::Cpu, "snapshot actual device mismatch");
    }
    std::vector<Update> synth_updates;
    require(session.synthesize(synthesis_request()).has_value(), "first synthesize should be accepted");
    synth_updates = wait_synthesis(session);
    {
        const auto* finished = find_update<SynthesisFinished>(synth_updates);
        require(finished != nullptr, "SynthesisFinished missing");
        require(finished->result.outcome == Outcome::Succeeded, "synthesis should succeed");
        require(finished->result.output_path == kOutput, "output path mismatch");
        require(finished->result.audio_seconds == 1.25, "audio seconds mismatch");
        require(finished->result.execution.actual == Device::Cpu, "synthesis actual device mismatch");
        const auto* plan = find_update<PlanReady>(synth_updates);
        const auto* chunk = find_update<ChunkStarted>(synth_updates);
        const auto* step = find_update<StepCompleted>(synth_updates);
        const auto* saved = find_update<SavedFile>(synth_updates);
        require(plan && plan->chunks == 1 && plan->total_seconds == 1.25, "plan update mismatch");
        require(chunk && chunk->index == 1 && chunk->total == 1 && chunk->seconds == 1.25, "chunk update mismatch");
        require(step && step->step == 1 && step->total == 1 && step->seconds == 0.10, "step update mismatch");
        require(saved && saved->path == kOutput && saved->seconds == 1.25, "saved update mismatch");
        const int plan_index = index_of(synth_updates, [](const Update& u) { return std::holds_alternative<PlanReady>(u); });
        const int saved_index = index_of(synth_updates, [](const Update& u) { return std::holds_alternative<SavedFile>(u); });
        const int done_index = index_of(synth_updates, [](const Update& u) {
            const auto* stage = std::get_if<StageChanged>(&u);
            return stage && stage->stage == Stage::Done;
        });
        const int finish_index = index_of(synth_updates, [](const Update& u) {
            return std::holds_alternative<SynthesisFinished>(u);
        });
        require(plan_index >= 0 && plan_index < saved_index && saved_index < done_index && done_index < finish_index,
                "update order must keep progress -> saved -> done -> SynthesisFinished");
    }
    wait_idle(session);
    require(session.synthesize(synthesis_request()).has_value(), "second synthesize should be accepted");
    wait_synthesis(session);
    wait_idle(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        require(state.synth_calls == 2, "second synthesize should call backend again");
        require(state.load_calls == 1, "second synthesize must reuse the loaded model");
        require(session.snapshot().loaded, "session should remain loaded after synthesis");
    }
    {
        auto mismatch = synthesis_request();
        mismatch.voice_dir = "other-voice";
        auto rejected = session.synthesize(mismatch);
        require(!rejected.has_value(), "mismatched voice must be rejected");
        require(rejected.error().kind == ErrorKind::ModelMismatch, "mismatch error kind wrong");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().synth_calls == 2, "mismatched request must not reach backend");
    }
    std::println("[ok] load progress, typed update order, model reuse and identity check");
}

void check_load_failure_and_cleanup() {
    reset_fake();
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.fail_load = true;
        state.load_error = "模型文件缺失：fake";
    }
    LongCatSession session;
    require(session.load(load_request()).has_value(), "failing load should still be accepted asynchronously");
    const auto updates = wait_load(session);
    const auto* finished = find_update<LoadFinished>(updates);
    require(finished != nullptr, "failed LoadFinished missing");
    require(finished->result.outcome == Outcome::Failed, "failed load outcome wrong");
    require(finished->result.error.kind == ErrorKind::ModelLoadFailed, "failed load error kind wrong");
    require(finished->result.error.message == "模型文件缺失：fake", "failed load message must pass through verbatim");
    wait_idle(session);
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Idle && !snapshot.loaded, "failed load must clear loaded state");
        require(snapshot.models_dir.empty() && snapshot.voice_dir.empty() && snapshot.encoder.empty(),
                "failed load must clear loaded identity");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().unload_calls >= 1, "failed load must unload backend to avoid half-loaded state");
        fake_state().fail_load = false;
    }
    require(session.load(load_request()).has_value(), "load retry after failure should be accepted");
    const auto retry = wait_load(session);
    const auto* retry_finished = find_update<LoadFinished>(retry);
    require(retry_finished && retry_finished->result.outcome == Outcome::Succeeded, "load retry should succeed");
    wait_idle(session);
    require(session.snapshot().loaded, "retry should leave session loaded");
    std::println("[ok] load failure message passthrough, state cleanup and retry");
}

void check_cancel_load_then_reload() {
    reset_fake();
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.block_load = true;
    }
    LongCatSession session;
    require(session.load(load_request()).has_value(), "blocking load should be accepted");
    require(wait_until([] {
        std::lock_guard lock(fake_state().mutex);
        return fake_state().entered_load;
    }), "blocking load did not reach backend");
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Loading && snapshot.busy && !snapshot.loaded,
                "loading snapshot flags wrong");
    }
    {
        auto rejected = session.synthesize(synthesis_request());
        require(!rejected.has_value() && rejected.error().kind == ErrorKind::Busy, "synthesize while loading must be Busy");
    }
    session.cancel();
    session.cancel();
    const auto updates = wait_load(session);
    const auto* finished = find_update<LoadFinished>(updates);
    require(finished && finished->result.outcome == Outcome::Cancelled, "cancelled load outcome wrong");
    require(finished->result.error.message == "已取消", "cancelled load message wrong");
    wait_idle(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        require(state.cancel_seen_load, "backend did not observe stop token on load");
        require(state.unload_calls >= 1, "cancelled load must unload backend");
        require(session.snapshot().state == SessionState::Idle && !session.snapshot().loaded,
                "cancelled load must not leave loaded state");
        state.block_load = false;
    }
    require(session.load(load_request()).has_value(), "load after cancel should be accepted");
    const auto reloaded = wait_load(session);
    const auto* reloaded_finished = find_update<LoadFinished>(reloaded);
    require(reloaded_finished && reloaded_finished->result.outcome == Outcome::Succeeded,
            "load after cancel should succeed");
    wait_idle(session);
    require(session.synthesize(synthesis_request()).has_value(), "synthesize after cancelled-load reload should be accepted");
    const auto synth = wait_synthesis(session);
    const auto* synth_finished = find_update<SynthesisFinished>(synth);
    require(synth_finished && synth_finished->result.outcome == Outcome::Succeeded, "synthesis after reload should succeed");
    wait_idle(session);
    std::println("[ok] cancel during load, cleanup and successful reload/reuse");
}

void check_busy_cancel_and_generation_reuse() {
    reset_fake();
    LongCatSession session;
    load_successfully(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.block_synth = true;
    }
    require(session.synthesize(synthesis_request()).has_value(), "blocking synthesize should be accepted");
    require(wait_until([] {
        std::lock_guard lock(fake_state().mutex);
        return fake_state().entered_synth;
    }), "blocking synthesize did not reach backend");
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Synthesizing && snapshot.busy && snapshot.loaded,
                "synthesizing snapshot flags wrong");
        auto release_rejected = session.release();
        require(!release_rejected.has_value() && release_rejected.error().kind == ErrorKind::Busy,
                "release while generating must be Busy");
        auto load_rejected = session.load(load_request());
        require(!load_rejected.has_value() && load_rejected.error().kind == ErrorKind::Busy,
                "load while generating must be Busy");
        auto synth_rejected = session.synthesize(synthesis_request());
        require(!synth_rejected.has_value() && synth_rejected.error().kind == ErrorKind::Busy,
                "second synthesize while generating must be Busy");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().synth_calls == 1, "busy submissions must not start backend work");
    }
    session.cancel();
    session.cancel();
    const auto cancelled_updates = wait_synthesis(session);
    const auto* cancelled = find_update<SynthesisFinished>(cancelled_updates);
    require(cancelled && cancelled->result.outcome == Outcome::Cancelled, "cancelled synthesis outcome wrong");
    require(cancelled->result.error.message == "已取消", "cancelled synthesis message wrong");
    wait_idle(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        require(state.cancel_seen_synth, "backend did not observe stop token on synthesize");
        state.block_synth = false;
    }
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Ready && snapshot.loaded && !snapshot.busy,
                "cancelled synthesis should return to Ready with model kept loaded");
    }
    require(session.synthesize(synthesis_request()).has_value(), "synthesize after cancel should be accepted");
    const auto reused = wait_synthesis(session);
    const auto* finished = find_update<SynthesisFinished>(reused);
    require(finished && finished->result.outcome == Outcome::Succeeded, "synthesis after cancel should succeed");
    wait_idle(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        require(state.synth_calls == 2, "generation after cancel should run again");
        require(state.load_calls == 1, "generation after cancel must reuse loaded model");
    }
    std::println("[ok] busy rejection, double cancel, cancelled-run reuse without reload");
}

void check_synthesis_failure_message_passthrough() {
    reset_fake();
    LongCatSession session;
    load_successfully(session);
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.fail_synth = true;
        state.synth_error = "所有分段都被裁剪为空，没有可写入的音频";
    }
    require(session.synthesize(synthesis_request()).has_value(), "failing synthesize should be accepted");
    const auto updates = wait_synthesis(session);
    const auto* finished = find_update<SynthesisFinished>(updates);
    require(finished && finished->result.outcome == Outcome::Failed, "failed synthesis outcome wrong");
    require(finished->result.error.kind == ErrorKind::SynthesisFailed, "failed synthesis error kind wrong");
    require(finished->result.error.message == "所有分段都被裁剪为空，没有可写入的音频",
            "failed synthesis message must pass through verbatim");
    wait_idle(session);
    require(session.snapshot().state == SessionState::Ready && session.snapshot().loaded,
            "failed synthesis should keep model loaded");
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.fail_synth = false;
    }
    require(session.synthesize(synthesis_request()).has_value(), "synthesize after failure should be accepted");
    const auto retry = wait_synthesis(session);
    require(find_update<SynthesisFinished>(retry)->result.outcome == Outcome::Succeeded,
            "synthesize retry after failure should succeed");
    wait_idle(session);
    std::println("[ok] synthesis failure passthrough and retry after failure");
}

void check_release_and_close_lifecycle() {
    reset_fake();
    LongCatSession session;
    load_successfully(session);
    require(session.release().has_value(), "release should be accepted when idle");
    wait_idle(session);
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Idle && !snapshot.loaded, "released session must be idle/unloaded");
        require(snapshot.models_dir.empty() && snapshot.voice_dir.empty(), "released session must clear identity");
        auto rejected = session.synthesize(synthesis_request());
        require(!rejected.has_value() && rejected.error().kind == ErrorKind::NotLoaded,
                "synthesize after release must report NotLoaded");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().unload_calls == 1, "release should unload backend exactly once");
    }
    load_successfully(session);
    session.close();
    {
        const auto snapshot = session.snapshot();
        require(snapshot.state == SessionState::Idle && !snapshot.busy && !snapshot.loaded,
                "closed session must be idle");
        auto load_rejected = session.load(load_request());
        require(!load_rejected.has_value() && load_rejected.error().kind == ErrorKind::Closed,
                "load after close must be Closed");
        auto synth_rejected = session.synthesize(synthesis_request());
        require(!synth_rejected.has_value() && synth_rejected.error().kind == ErrorKind::Closed,
                "synthesize after close must be Closed");
        auto release_rejected = session.release();
        require(!release_rejected.has_value() && release_rejected.error().kind == ErrorKind::Closed,
                "release after close must be Closed");
        require(session.drain().empty(), "closed session must drop pending updates");
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().unload_calls >= 2, "close must unload the backend");
    }
    session.close();
    std::println("[ok] release, closed-state rejection and idempotent close");
}

void check_destructor_joins_inflight_work() {
    reset_fake();
    {
        auto& state = fake_state();
        std::lock_guard lock(state.mutex);
        state.block_synth = true;
    }
    bool destroyed = false;
    {
        LongCatSession session;
        load_successfully(session);
        require(session.synthesize(synthesis_request()).has_value(), "blocking synthesize should be accepted");
        require(wait_until([] {
            std::lock_guard lock(fake_state().mutex);
            return fake_state().entered_synth;
        }), "blocking synthesize did not reach backend");
    }
    destroyed = true;
    require(destroyed, "destructor returned without hanging");
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().cancel_seen_synth, "destructor must request cooperative cancellation");
        require(fake_state().unload_calls >= 1, "destructor must join worker and unload backend");
    }
    std::println("[ok] destructor cancels, joins worker and unloads backend");
}

// —— 资产身份与音色包判定（审查 R12 / R15）——

std::string to_utf8_path(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

std::filesystem::path make_temp_root(std::string_view tag) {
    static std::atomic<unsigned> sequence{0};
    const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto root = std::filesystem::temp_directory_path() /
        std::format("mkvoc_longcat_{}_{}_{}", tag, ticks, sequence.fetch_add(1));
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root, ignored);
    return root;
}

void write_test_file(const std::filesystem::path& path, std::string_view bytes) {
    std::error_code ignored;
    std::filesystem::create_directories(path.parent_path(), ignored);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "cannot create asset fixture file");
    if (!bytes.empty()) out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    require(static_cast<bool>(out), "cannot write asset fixture file");
}

// 仅构造扫描所需的 ZIP 目录字段，真实 Torch 序列化另由工作台用例覆盖。
std::string profile_directory_fixture() {
    std::string archive = "PK\x03\x04";
    for (const std::string name : {"pack/data.pkl", "pack/data/0", "pack/data/1"}) {
        std::string record(46, '\0');
        record.replace(0, 4, "PK\x01\x02");
        record[24] = 8;
        record[28] = static_cast<char>(name.size());
        archive += record + name;
    }
    std::string end(22, '\0');
    end.replace(0, 4, "PK\x05\x06");
    end[12] = static_cast<char>(archive.size() - 4);
    end[16] = 4;
    return archive + end;
}

// 真实临时目录夹具：模型目录 + 音色包，供服务资产身份检查使用。
struct AssetFixture {
    std::filesystem::path root;
    std::filesystem::path models;
    std::filesystem::path voice;
    std::string models_utf8;
    std::string voice_utf8;

    explicit AssetFixture(std::string_view tag) : root(make_temp_root(tag)), models(root / "models"), voice(root / "voice") {
        write_test_file(models / "text_encoder.pt", "text-encoder-1");
        write_test_file(models / "vae_decoder.pt", "vae-decoder-1");
        write_test_file(models / "vae_encoder.pt", "vae-encoder-1");
        write_test_file(models / "umt5_spiece.model", "spiece-1");
        write_test_file(models / "dit_lt256_pkg" / "shape.txt", "256 256");
        write_test_file(models / "dit_lt256_pkg" / "abc_weights.blob", "dit-weights-1");
        write_test_file(voice / "profile.pt", profile_directory_fixture());
        write_test_file(voice / "source.txt", "参考台词abc");
        write_test_file(voice / "source.wav", "wav-1");
        models_utf8 = to_utf8_path(models);
        voice_utf8 = to_utf8_path(voice);
    }

    ~AssetFixture() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }

    AssetFixture(const AssetFixture&) = delete;
    AssetFixture& operator=(const AssetFixture&) = delete;
};

LoadRequest fixture_load_request(const AssetFixture& fixture) {
    LoadRequest request = load_request();
    request.models_dir = fixture.models_utf8;
    request.voice_dir = fixture.voice_utf8;
    request.encoder = kEncoder;
    return request;
}

SynthesisRequest fixture_synthesis_request(const AssetFixture& fixture) {
    SynthesisRequest request = synthesis_request();
    request.models_dir = fixture.models_utf8;
    request.voice_dir = fixture.voice_utf8;
    request.encoder = kEncoder;
    return request;
}

void check_voice_asset_assessment() {
    AssetFixture fixture("voice_assess");
    {
        const auto assessment = assess_voice_assets(VoiceAssetFacts{});
        require(!assessment.can_synthesize && !assessment.can_preview, "empty voice facts must be unusable");
        require(assessment.synthesize_hint.find("profile.pt") != std::string::npos &&
                    assessment.preview_hint.find("source.wav") != std::string::npos,
                "empty voice facts must explain missing profile and preview audio");
    }
    {
        const auto facts = assets::inspect_voice_assets(fixture.voice_utf8);
        require(facts.has_profile && facts.profile_readable, "fixture profile.pt must be readable");
        require(facts.has_source_text && !facts.source_text_empty, "fixture source.txt must be non-empty");
        require(facts.has_preview_audio, "fixture source.wav must be detected");
        const auto assessment = assess_voice_assets(facts);
        require(assessment.can_synthesize && assessment.can_preview, "complete voice pack must be usable");
        require(assessment.synthesize_hint.empty() && assessment.preview_hint.empty(),
                "usable voice pack must not carry hints");
    }
    // 缺试听 WAV 只影响试听：模型加载只需要 profile.pt + source.txt。
    std::filesystem::remove(fixture.voice / "source.wav");
    {
        const auto assessment = assess_voice_assets(assets::inspect_voice_assets(fixture.voice_utf8));
        require(assessment.can_synthesize && !assessment.can_preview,
                "missing source.wav must only block preview");
        require(assessment.preview_hint.find("source.wav") != std::string::npos,
                "missing source.wav hint must name the file");
    }
    write_test_file(fixture.voice / "source.wav", "wav-again");
    // 缺 source.txt 不可合成。
    std::filesystem::remove(fixture.voice / "source.txt");
    {
        const auto assessment = assess_voice_assets(assets::inspect_voice_assets(fixture.voice_utf8));
        require(!assessment.can_synthesize, "missing source.txt must block synthesis");
        require(assessment.synthesize_hint.find("source.txt") != std::string::npos,
                "missing source.txt hint must name the file");
    }
    // 空白文本等同空台词。
    write_test_file(fixture.voice / "source.txt", " \r\n\t ");
    {
        const auto assessment = assess_voice_assets(assets::inspect_voice_assets(fixture.voice_utf8));
        require(!assessment.can_synthesize, "blank source.txt must block synthesis");
        require(assessment.synthesize_hint.find("空") != std::string::npos, "blank text hint must mention empty text");
    }
    write_test_file(fixture.voice / "source.txt", "参考台词");
    write_test_file(fixture.voice / "profile.pt", "PK-not-a-profile");
    require(!assets::inspect_voice_assets(fixture.voice_utf8).profile_readable,
            "nonempty garbage profile must fail the shared archive preflight");
    // 0 字节 profile 不可读/无效。
    write_test_file(fixture.voice / "profile.pt", "");
    {
        const auto assessment = assess_voice_assets(assets::inspect_voice_assets(fixture.voice_utf8));
        require(!assessment.can_synthesize, "empty profile.pt must block synthesis");
        require(assessment.synthesize_hint.find("profile.pt") != std::string::npos,
                "empty profile hint must name the file");
    }
    std::filesystem::remove(fixture.voice / "profile.pt");
    {
        const auto assessment = assess_voice_assets(assets::inspect_voice_assets(fixture.voice_utf8));
        require(!assessment.can_synthesize, "missing profile.pt must block synthesis");
        require(assessment.synthesize_hint.find("profile.pt") != std::string::npos,
                "missing profile hint must name the file");
    }
    std::println("[ok] voice asset assessment: complete, missing wav/source/profile, blank text");
}

void check_asset_replaced_while_loading() {
    reset_fake();
    AssetFixture fixture("asset_during_load");
    LongCatSession session;
    auto& state = fake_state();
    {
        std::lock_guard lock(state.mutex);
        state.block_load = true;
    }
    require(session.load(fixture_load_request(fixture)).has_value(), "blocked load");
    require(wait_until([&] {
        std::lock_guard lock(state.mutex);
        return state.entered_load;
    }), "load must reach backend");
    write_test_file(fixture.voice / "source.txt", "changed while loading");
    {
        std::lock_guard lock(state.mutex);
        state.block_load = false;
        state.changed.notify_all();
    }
    const auto updates = wait_load(session);
    const auto* done = find_update<LoadFinished>(updates);
    require(done && done->result.error.kind == ErrorKind::ModelMismatch && !session.snapshot().loaded,
            "mixed asset versions must be rejected");
    require(session.load(fixture_load_request(fixture)).has_value(), "immediate retry after terminal event");
    const auto retry = wait_load(session);
    const auto* loaded = find_update<LoadFinished>(retry);
    require(loaded && loaded->result.outcome == Outcome::Succeeded && !session.busy(), "retry must finish idle");
}

void check_asset_identity_and_reload() {
    reset_fake();
    AssetFixture fixture("asset_identity");
    LongCatSession session;
    const LoadRequest load = fixture_load_request(fixture);
    require(session.load(load).has_value(), "asset fixture load should be accepted");
    {
        const auto updates = wait_load(session);
        const auto* finished = find_update<LoadFinished>(updates);
        require(finished != nullptr && finished->result.outcome == Outcome::Succeeded,
                "asset fixture load should succeed");
    }
    wait_idle(session);
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().load_calls == 1 && !fake_state().last_load_discard,
                "initial load must not force discard_previous");
    }
    const SynthesisRequest synth = fixture_synthesis_request(fixture);
    require(session.synthesize(synth).has_value(), "synthesize with unchanged assets should be accepted");
    wait_synthesis(session);
    wait_idle(session);
    // 仅更换试听 WAV：参考资产身份不变，不应触发引擎重载。
    write_test_file(fixture.voice / "source.wav", "wav-2-different");
    require(session.synthesize(synth).has_value(), "source.wav-only change must not require reload");
    wait_synthesis(session);
    wait_idle(session);
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().load_calls == 1, "source.wav-only change must reuse the loaded engine");
    }
    require(!session.snapshot().assets_changed, "source.wav-only change must not mark assets changed");
    // 参考台词同大小覆盖并恢复修改时间：只有内容摘要能识别。
    const auto old_time = std::filesystem::last_write_time(fixture.voice / "source.txt");
    write_test_file(fixture.voice / "source.txt", "参考台词xyz");
    std::filesystem::last_write_time(fixture.voice / "source.txt", old_time);
    int synth_calls = 0;
    {
        std::lock_guard lock(fake_state().mutex);
        synth_calls = fake_state().synth_calls;
    }
    {
        const auto rejected = session.synthesize(synth);
        require(!rejected.has_value(), "changed reference text with same size/mtime must be rejected");
        require(rejected.error().kind == ErrorKind::ModelMismatch, "changed reference text error kind mismatch");
        require(rejected.error().message.find("重新加载") != std::string::npos,
                "changed reference text must ask for reload");
    }
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().synth_calls == synth_calls, "rejected synthesize must not reach backend");
    }
    require(session.snapshot().assets_changed, "snapshot must expose assets_changed");
    // 同路径内容变化后的重新加载必须强制卸载重载（不能按路径复用）。
    require(session.load(load).has_value(), "reload after asset change should be accepted");
    {
        const auto updates = wait_load(session);
        const auto* finished = find_update<LoadFinished>(updates);
        require(finished != nullptr && finished->result.outcome == Outcome::Succeeded, "reload should succeed");
    }
    wait_idle(session);
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().load_calls == 2, "reload after content change must invoke backend");
        require(fake_state().last_load_discard, "same-path content change must force discard_previous");
    }
    require(!session.snapshot().assets_changed, "successful reload must clear assets_changed");
    require(session.synthesize(synth).has_value(), "synthesize after reload should be accepted");
    wait_synthesis(session);
    wait_idle(session);
    // 模型资产原子替换（rename 覆盖同一路径）：同样必须要求重载。
    const auto replacement = fixture.models / "vae_decoder.replacement";
    write_test_file(replacement, "vae-decoder-2");
    std::error_code rename_error;
    std::filesystem::rename(replacement, fixture.models / "vae_decoder.pt", rename_error);
    if (rename_error) {
        rename_error.clear();
        std::filesystem::remove(fixture.models / "vae_decoder.pt", rename_error);
        rename_error.clear();
        std::filesystem::rename(replacement, fixture.models / "vae_decoder.pt", rename_error);
    }
    require(!rename_error, "atomic model replacement fixture failed");
    {
        const auto rejected = session.synthesize(synth);
        require(!rejected.has_value() && rejected.error().kind == ErrorKind::ModelMismatch,
                "replaced model asset must be rejected before reuse");
    }
    require(session.load(load).has_value(), "reload after model change should be accepted");
    {
        const auto updates = wait_load(session);
        const auto* finished = find_update<LoadFinished>(updates);
        require(finished != nullptr && finished->result.outcome == Outcome::Succeeded, "model reload should succeed");
    }
    wait_idle(session);
    {
        std::lock_guard lock(fake_state().mutex);
        require(fake_state().last_load_discard, "replaced model must force discard_previous");
    }
    std::println("[ok] asset identity reuse, audio-only change, same-size text change and atomic model replace");
}

} // namespace

namespace voc::inference::longcat::detail {

std::unique_ptr<Backend> make_backend() { return std::make_unique<FakeBackend>(); }

} // namespace voc::inference::longcat::detail

int main() {
    try {
        check_idle_device_and_submission_errors();
        check_load_and_reuse();
        check_load_failure_and_cleanup();
        check_cancel_load_then_reload();
        check_busy_cancel_and_generation_reuse();
        check_synthesis_failure_message_passthrough();
        check_release_and_close_lifecycle();
        check_destructor_joins_inflight_work();
        check_voice_asset_assessment();
        check_asset_replaced_while_loading();
        check_asset_identity_and_reload();
        std::println("all LongCat service checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println("LongCat service check failed: {}", error.what());
        return 1;
    } catch (...) {
        std::println("LongCat service check failed: unknown exception");
        return 1;
    }
}
