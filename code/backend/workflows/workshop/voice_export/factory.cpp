module;

module voc.workshop;
import std;
import voc.tasks.job;
import voc.workflows.workshop.voice_export;

extern "C++" {
namespace voc {
namespace {

int to_log_level(vocsp::Level level) {
    switch (level) {
    case vocsp::Level::Info: return 0;
    case vocsp::Level::Stage: return 1;
    case vocsp::Level::Warning: return 3;
    case vocsp::Level::Error: return 4;
    case vocsp::Level::Success: return 5;
    }
    return 0;
}

// Domain events / summary adapter. tasks::Job owns the worker thread, the single
// active slot, cancellation and the terminal state; this sink only keeps the
// log/progress/partial queues and the final summary consumed by the UI.
struct FactoryEventSink {
    mutable std::mutex mutex;
    std::vector<FactoryLine> lines;
    FactoryProgress progress;
    bool has_progress = false;
    std::vector<vocsp::PartialCut> partials;
    vocsp::Summary summary;
    bool has_summary = false;

    void reset() {
        std::lock_guard lock(mutex);
        lines.clear();
        partials.clear();
        progress = FactoryProgress{};
        has_progress = false;
        summary = vocsp::Summary{};
        has_summary = false;
    }

    void push_line(int level, std::string text) {
        std::lock_guard lock(mutex);
        lines.push_back({std::move(text), level});
        if (lines.size() > 2000) lines.erase(lines.begin(), lines.begin() + 500);
    }

    void push_progress(int done, int total, std::string_view character) {
        std::lock_guard lock(mutex);
        progress.done = done;
        progress.total = total;
        progress.character = std::string(character);
        has_progress = true;
    }

    void push_partial(const vocsp::PartialCut& partial) {
        std::lock_guard lock(mutex);
        partials.push_back(partial);
        if (partials.size() > 2000) partials.erase(partials.begin(), partials.begin() + 500);
    }

    void publish_summary(vocsp::Summary value, bool cancelled) {
        std::lock_guard lock(mutex);
        value.cancelled = cancelled;
        summary = std::move(value);
        has_summary = true;
    }
};

} // namespace

struct FactoryRunner::Impl {
    // Declared before job: job is destroyed first (cancels and joins the worker)
    // while the event sink is still alive.
    std::shared_ptr<FactoryEventSink> events = std::make_shared<FactoryEventSink>();
    tasks::Job<std::monostate> job;
    mutable std::mutex start_mutex;
};

FactoryRunner::FactoryRunner() : impl_(std::make_unique<Impl>()) {}
FactoryRunner::~FactoryRunner() = default;

void FactoryRunner::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    impl_->job.set_completion_signal(std::move(signal));
}


bool FactoryRunner::start(const vocsp::Options& options) {
    auto& impl = *impl_;
    std::lock_guard start_lock(impl.start_mutex);
    if (impl.job.running()) return false;
    auto events = impl.events;
    events->reset();
    try {
        return impl.job.start([events, options](tasks::JobContext context) -> std::monostate {
            vocsp::Events callbacks;
            callbacks.log = [events](vocsp::Level level, std::string_view text) {
                events->push_line(to_log_level(level), std::string(text));
            };
            callbacks.progress = [events](int done, int total, std::string_view character) {
                events->push_progress(done, total, character);
            };
            callbacks.partial = [events](const vocsp::PartialCut& partial) {
                events->push_partial(partial);
            };

            vocsp::Summary summary;
            try {
                summary = vocsp::generate(options, callbacks, context.stop);
            } catch (const std::exception& e) {
                summary.failed += 1;
                summary.errors.push_back(e.what());
                events->push_line(to_log_level(vocsp::Level::Error), std::string("生成失败：") + e.what());
            }
            events->publish_summary(std::move(summary), context.stop.stop_requested());
            return {};
        });
    } catch (...) {
        return false;
    }
}

void FactoryRunner::cancel() { impl_->job.cancel(); }

bool FactoryRunner::running() const { return impl_->job.running(); }

std::vector<FactoryLine> FactoryRunner::drain_lines() {
    auto& events = *impl_->events;
    std::lock_guard lock(events.mutex);
    std::vector<FactoryLine> out;
    out.swap(events.lines);
    return out;
}

bool FactoryRunner::take_progress(FactoryProgress& out) {
    auto& events = *impl_->events;
    std::lock_guard lock(events.mutex);
    if (!events.has_progress) return false;
    out = events.progress;
    events.has_progress = false;
    return true;
}

std::vector<vocsp::PartialCut> FactoryRunner::take_partials() {
    auto& events = *impl_->events;
    std::lock_guard lock(events.mutex);
    std::vector<vocsp::PartialCut> out;
    out.swap(events.partials);
    return out;
}

bool FactoryRunner::take_summary(vocsp::Summary& out) {
    auto& impl = *impl_;
    {
        auto& events = *impl.events;
        std::lock_guard lock(events.mutex);
        if (!events.has_summary) return false;
        out = std::move(events.summary);
        events.has_summary = false;
    }
    // The summary is the last write of the work item. Wait until Job publishes the
    // terminal state so callers observing the summary also observe running() == false
    // and can immediately start the next run.
    while (impl.job.running()) std::this_thread::yield();
    return true;
}

} // namespace voc
} // extern "C++"
