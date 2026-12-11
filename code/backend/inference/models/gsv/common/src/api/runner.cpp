module;

module gsv.inference;
import std;
import gsv;

extern "C++" {
namespace gsv {

Runner::~Runner() { reset(); }

Events Runner::make_events(bool streaming) {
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

void Runner::push(Event event) {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(std::move(event));
}

bool Runner::load(const Request& request) {
    return load_with_weights(request, {});
}

bool Runner::load_with_weights(const Request& request, const WeightSources& weights) {
    if (busy()) {
        return false;
    }    if (thread_.joinable()) {
        thread_.join();
    }
    stop_ = std::stop_source{};
    loading_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, request, weights]() { run_load(request, weights); });
    } catch (...) {
        loading_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

bool Runner::prepare_reference(const Request& request) {
    if (busy()) {
        return false;
    }    if (thread_.joinable()) {
        thread_.join();
    }
    stop_ = std::stop_source{};
    loading_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, request]() { run_prepare(request); });
    } catch (...) {
        loading_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

bool Runner::start(const Request& request) {
    if (busy()) {
        return false;
    }    if (thread_.joinable()) {
        thread_.join();
    }
    stop_ = std::stop_source{};
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, request]() { run_generate(request, false); });
    } catch (...) {
        running_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

bool Runner::start_stream(const Request& request) { return start_stream(request,false); }

bool Runner::start_stream(const Request& request, bool semantic) {
    if (busy()) {
        return false;
    }    if (thread_.joinable()) {
        thread_.join();
    }
    stop_ = std::stop_source{};
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, request, semantic]() { run_generate(request, true, semantic); });
    } catch (...) {
        running_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

bool Runner::start_fragment(const Request& request, bool parallel_infer) {
    if (busy()) {
        return false;
    }
    if (thread_.joinable()) {
        thread_.join();
    }
    stop_ = std::stop_source{};
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this, request, parallel_infer]() { run_fragment(request, parallel_infer); });
    } catch (...) {
        running_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

void Runner::run_fragment(Request request, bool parallel_infer) {
    // 分段返回的音频也走 Event::Kind::Audio（与流式同一出口），因此 make_events(true)。
    const Events events = make_events(true);
    Result generated = engine_.generate_fragment(request, events, stop_.get_token(), parallel_infer);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        result_ = generated;
    }
    running_.store(false, std::memory_order_release);
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = generated.ok;
    event.cancelled = generated.cancelled;
    event.text = generated.error;
    event.seconds = generated.seconds;
    push(std::move(event));
}

void Runner::run_load(const Request& request, const WeightSources& weights) {
    const Events events = make_events(false);
    Engine candidate;
    const Status status = candidate.load_with_sovits_base(
        request, weights.gpt, weights.sovits, weights.sovits_base, events, stop_.get_token());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (status.ok) engine_ = std::move(candidate);
        result_ = Result{};
        result_.ok = status.ok;
        result_.cancelled = status.cancelled;
        result_.error = status.error;
    }
    Event event;
    loading_.store(false, std::memory_order_release);
    event.kind = Event::Kind::Finished;
    event.ok = status.ok;
    event.cancelled = status.cancelled;
    event.text = status.error;
    push(std::move(event));
}

void Runner::run_prepare(Request request) {
    const Events events = make_events(false);
    const Status status = engine_.prepare_reference(request, events, stop_.get_token());
    result_ = Result{};
    result_.ok = status.ok;
    result_.cancelled = status.cancelled;
    result_.error = status.error;
    Event event;
    loading_.store(false, std::memory_order_release);
    event.kind = Event::Kind::Finished;
    event.ok = status.ok;
    event.cancelled = status.cancelled;
    event.text = status.error;
    push(std::move(event));
}

void Runner::run_generate(Request request, bool streaming, bool semantic) {
    const Events events = make_events(streaming);
    Result generated = semantic ? engine_.generate_semantic_stream(request, {}, events, stop_.get_token())
                                 : streaming ? engine_.generate_stream(request, events, stop_.get_token())
                                 : engine_.generate(request, events, stop_.get_token());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        result_ = generated;
    }
    running_.store(false, std::memory_order_release);
    Event event;
    event.kind = Event::Kind::Finished;
    event.ok = generated.ok;
    event.cancelled = generated.cancelled;
    event.text = generated.error;
    event.seconds = generated.seconds;
    push(std::move(event));
}

std::vector<Event> Runner::drain() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Event> events;
    events.reserve(queue_.size());
    while (!queue_.empty()) {
        events.push_back(std::move(queue_.front()));
        queue_.pop_front();
    }
    return events;
}

void Runner::cancel() { stop_.request_stop(); }

void Runner::reset() {
    stop_.request_stop();
    if (thread_.joinable()) {
        thread_.join();
    }
    running_.store(false, std::memory_order_release);
    loading_.store(false, std::memory_order_release);
    engine_.unload();
}

bool Runner::running() const { return running_.load(std::memory_order_acquire); }
bool Runner::loading() const { return loading_.load(std::memory_order_acquire); }
bool Runner::busy() const { return running() || loading(); }
bool Runner::loaded() const { return engine_.loaded(); }
bool Runner::reference_ready() const { return engine_.reference_ready(); }

Result Runner::result() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return result_;
}

}  // namespace gsv
} // extern "C++"
