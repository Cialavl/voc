module;

module gsv.inference;
import std;
import gsv;
import voc.tasks.job;

extern "C++" {
namespace gsv {

namespace {
enum class RunnerOperation { None, Load, Prepare, Generate };
}

struct Runner::Impl {
    struct State {
        mutable std::mutex mutex;
        std::deque<Event> queue;
        Result result;
    };

    // Declaration order is deliberate: job is destroyed first (cancels and joins
    // its worker) before the state and the engine are released.
    Engine engine;
    std::shared_ptr<State> state = std::make_shared<State>();
    voc::tasks::Job<std::monostate> job;
    std::mutex start_mutex;
    std::atomic<RunnerOperation> operation{RunnerOperation::None};

    Events make_events(bool streaming);
    void push(Event event);
    void run_load(const Request& request, const WeightSources& weights, std::stop_token stop);
    void run_prepare(const Request& request, std::stop_token stop);
    void run_generate(const Request& request, bool streaming, bool semantic, std::stop_token stop);
    void run_fragment(const Request& request, bool parallel_infer, std::stop_token stop);
    bool running() const;
    bool loading() const;
    void reset();
};

Events Runner::Impl::make_events(bool streaming) {
    Events events;
    events.log = [this](Level level, std::string_view text) {
        Event event;
        event.kind = Event::Kind::Log;
        event.level = level;
        event.text.assign(text);
        push(std::move(event));
    };
    events.stage = [this](Stage stage) {
        Event event;
        event.kind = Event::Kind::Stage;
        event.stage = stage;
        push(std::move(event));
    };
    events.plan = [this](int chunks, double seconds) {
        Event event;
        event.kind = Event::Kind::Plan;
        event.chunk_count = chunks;
        event.seconds = seconds;
        push(std::move(event));
    };
    events.chunk = [this](int index, int count, double seconds) {
        Event event;
        event.kind = Event::Kind::Chunk;
        event.chunk_index = index;
        event.chunk_count = count;
        event.seconds = seconds;
        push(std::move(event));
    };
    events.saved = [this](std::string_view wav, double seconds) {
        Event event;
        event.kind = Event::Kind::Saved;
        event.text.assign(wav);
        event.seconds = seconds;
        push(std::move(event));
    };
    if (streaming) {
        events.audio = [this](const std::int16_t* samples, std::size_t count, int sample_rate, bool last) {
            Event event;
            event.kind = Event::Kind::Audio;
            if (count) event.samples.assign(samples, samples + count);
            event.sample_rate = sample_rate;
            event.last = last;
            push(std::move(event));
        };
    }
    return events;
}

void Runner::Impl::push(Event event) {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->queue.push_back(std::move(event));
}

void Runner::Impl::run_load(const Request& request, const WeightSources& weights, std::stop_token stop) {
    const Events events = make_events(false);
    Engine candidate;
    const Status status = candidate.load_with_sovits_base(
        request, weights.gpt, weights.sovits, weights.sovits_base, events, stop);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (status.ok) engine = std::move(candidate);
        state->result = Result{};
        state->result.ok = status.ok;
        state->result.cancelled = status.cancelled;
        state->result.error = status.error;
    }
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = status.ok;
    event.cancelled = status.cancelled;
    event.text = status.error;
    push(std::move(event));
}

void Runner::Impl::run_prepare(const Request& request, std::stop_token stop) {
    const Events events = make_events(false);
    const Status status = engine.prepare_reference(request, events, stop);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->result = Result{};
        state->result.ok = status.ok;
        state->result.cancelled = status.cancelled;
        state->result.error = status.error;
    }
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = status.ok;
    event.cancelled = status.cancelled;
    event.text = status.error;
    push(std::move(event));
}

void Runner::Impl::run_generate(const Request& request, bool streaming, bool semantic, std::stop_token stop) {
    const Events events = make_events(streaming);
    Result generated = semantic ? engine.generate_semantic_stream(request, {}, events, stop)
                                : streaming ? engine.generate_stream(request, events, stop)
                                            : engine.generate(request, events, stop);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->result = generated;
    }
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = generated.ok;
    event.cancelled = generated.cancelled;
    event.text = generated.error;
    event.seconds = generated.seconds;
    push(std::move(event));
}

void Runner::Impl::run_fragment(const Request& request, bool parallel_infer, std::stop_token stop) {
    // 分段返回的音频也走 Event::Kind::Audio（与流式同一出口），因此 make_events(true)。
    const Events events = make_events(true);
    Result generated = engine.generate_fragment(request, events, stop, parallel_infer);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->result = generated;
    }
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = generated.ok;
    event.cancelled = generated.cancelled;
    event.text = generated.error;
    event.seconds = generated.seconds;
    push(std::move(event));
}

bool Runner::Impl::running() const {
    return job.running() && operation.load(std::memory_order_acquire) == RunnerOperation::Generate;
}

bool Runner::Impl::loading() const {
    const auto op = operation.load(std::memory_order_acquire);
    return job.running() && (op == RunnerOperation::Load || op == RunnerOperation::Prepare);
}

void Runner::Impl::reset() {
    std::lock_guard start_lock(start_mutex);
    job.cancel();
    // The work item is the only user of the engine; once Job has published its
    // terminal state the engine call has returned and can be unloaded safely.
    while (job.running()) std::this_thread::yield();
    operation.store(RunnerOperation::None, std::memory_order_release);
    engine.unload();
}

Runner::Runner() : impl_(std::make_unique<Impl>()) {}
Runner::~Runner() { reset(); }

void Runner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    impl_->job.set_completion_signal(std::move(signal));
}


bool Runner::load(const Request& request) {
    return load_with_weights(request, {});
}

bool Runner::load_with_weights(const Request& request, const WeightSources& weights) {
    auto& self = *impl_;
    std::lock_guard start_lock(self.start_mutex);
    if (self.job.running()) return false;
    self.operation.store(RunnerOperation::Load, std::memory_order_release);
    try {
        return self.job.start([this, request, weights](voc::tasks::JobContext context) -> std::monostate {
            impl_->run_load(request, weights, context.stop);
            return {};
        });
    } catch (...) {
        return false;
    }
}

bool Runner::prepare_reference(const Request& request) {
    auto& self = *impl_;
    std::lock_guard start_lock(self.start_mutex);
    if (self.job.running()) return false;
    self.operation.store(RunnerOperation::Prepare, std::memory_order_release);
    try {
        return self.job.start([this, request](voc::tasks::JobContext context) -> std::monostate {
            impl_->run_prepare(request, context.stop);
            return {};
        });
    } catch (...) {
        return false;
    }
}

bool Runner::start(const Request& request) {
    auto& self = *impl_;
    std::lock_guard start_lock(self.start_mutex);
    if (self.job.running()) return false;
    self.operation.store(RunnerOperation::Generate, std::memory_order_release);
    try {
        return self.job.start([this, request](voc::tasks::JobContext context) -> std::monostate {
            impl_->run_generate(request, false, false, context.stop);
            return {};
        });
    } catch (...) {
        return false;
    }
}

bool Runner::start_stream(const Request& request) { return start_stream(request, false); }

bool Runner::start_stream(const Request& request, bool semantic) {
    auto& self = *impl_;
    std::lock_guard start_lock(self.start_mutex);
    if (self.job.running()) return false;
    self.operation.store(RunnerOperation::Generate, std::memory_order_release);
    try {
        return self.job.start([this, request, semantic](voc::tasks::JobContext context) -> std::monostate {
            impl_->run_generate(request, true, semantic, context.stop);
            return {};
        });
    } catch (...) {
        return false;
    }
}

bool Runner::start_fragment(const Request& request, bool parallel_infer) {
    auto& self = *impl_;
    std::lock_guard start_lock(self.start_mutex);
    if (self.job.running()) return false;
    self.operation.store(RunnerOperation::Generate, std::memory_order_release);
    try {
        return self.job.start([this, request, parallel_infer](voc::tasks::JobContext context) -> std::monostate {
            impl_->run_fragment(request, parallel_infer, context.stop);
            return {};
        });
    } catch (...) {
        return false;
    }
}

std::vector<Event> Runner::drain() {
    auto& state = *impl_->state;
    std::lock_guard<std::mutex> lock(state.mutex);
    std::vector<Event> events;
    events.reserve(state.queue.size());
    while (!state.queue.empty()) {
        events.push_back(std::move(state.queue.front()));
        state.queue.pop_front();
    }
    return events;
}

void Runner::cancel() {
    if (impl_) impl_->job.cancel();
}

void Runner::reset() {
    if (impl_) impl_->reset();
}

bool Runner::running() const { return impl_ && impl_->running(); }
bool Runner::loading() const { return impl_ && impl_->loading(); }
bool Runner::busy() const { return impl_ && impl_->job.running(); }
bool Runner::loaded() const { return impl_ && impl_->engine.loaded(); }
bool Runner::reference_ready() const { return impl_ && impl_->engine.reference_ready(); }

Result Runner::result() const {
    auto& state = *impl_->state;
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.result;
}

} // namespace gsv
} // extern "C++"
