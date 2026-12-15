export module voc.tasks.job;
import std;
export import voc.tasks.tasks;

export namespace voc::tasks {

enum class JobStatus { Idle, Running, Cancelling, Succeeded, Failed, Cancelled };

struct JobProgress {
    double fraction = 0.0;
    std::string stage;
};

struct JobSnapshot {
    JobStatus status = JobStatus::Idle;
    JobProgress progress;
    std::string error;
};

// Borrowed by the running work item. Calling report after the item has finished,
// been cancelled, or been superseded by a newer run is ignored.
class JobContext {
public:
    JobContext(std::stop_token token, std::function<void(double, std::string)> report)
        : stop(token), report_(std::move(report)) {}

    std::stop_token stop;

    void report(double fraction, std::string stage) const {
        if (report_) report_(fraction, std::move(stage));
    }

private:
    std::function<void(double, std::string)> report_;
};

// A single reusable job slot: one active run, a per-run stop source, coalesced
// progress, and an optional typed result. Cancellation is bound to the run's
// generation, so a late cancel can never stop a newer run. Destruction requests
// cancellation and joins through Lane; work must honor its stop token to make
// cancellation prompt.
template<class Value>
class Job {
public:
    using Work = std::function<Value(JobContext)>;

    Job() : state_(std::make_shared<State>()) {}
    ~Job() { cancel(); }
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    // Installs (or clears) a notification invoked on the worker thread after the
    // terminal state and value have been published. Clearing waits for an
    // in-flight notification. The callback must not call this function or start().
    void set_completion_signal(std::move_only_function<void() noexcept> signal) {
        std::lock_guard lock(state_->completion_mutex);
        state_->completion_signal = std::move(signal);
    }

    bool start(Work work) {
        if (!work) return false;
        std::uint64_t generation = 0;
        std::stop_token stop;
        // Serialize a new generation with a finishing notification, so a caller
        // observes the previous completion before the slot accepts new work.
        std::lock_guard completion_lock(state_->completion_mutex);
        {
            std::lock_guard lock(state_->mutex);
            if (state_->status == JobStatus::Running || state_->status == JobStatus::Cancelling)
                return false;
            generation = ++state_->generation;
            state_->stop = std::stop_source{};
            stop = state_->stop.get_token();
            state_->status = JobStatus::Running;
            state_->progress = {};
            state_->value.reset();
            state_->error.clear();
        }
        const auto state = state_;
        try {
            lane_.submit([state, generation, stop, work = std::move(work)](std::stop_token) mutable {
                std::optional<Value> value;
                std::string failure;
                try {
                    JobContext context{stop, [state, generation](double fraction, std::string stage) {
                        std::lock_guard lock(state->mutex);
                        if (state->generation != generation || state->status != JobStatus::Running) return;
                        state->progress.fraction = std::isfinite(fraction) ? std::clamp(fraction, 0.0, 1.0) : 0.0;
                        state->progress.stage = std::move(stage);
                    }};
                    value.emplace(work(context));
                } catch (const std::exception& error) {
                    failure = error.what();
                } catch (...) {
                    failure = "task failed with an unknown exception";
                }
                // Publish the terminal state and run the completion notification
                // under the same lock that start() takes, without holding the
                // state mutex while user code runs.
                std::lock_guard completion_lock(state->completion_mutex);
                {
                    std::lock_guard lock(state->mutex);
                    if (state->generation != generation) return;
                    if (stop.stop_requested() || state->status == JobStatus::Cancelling) {
                        state->status = JobStatus::Cancelled;
                        state->value.reset();
                        state->error.clear();
                    } else if (value) {
                        state->status = JobStatus::Succeeded;
                        state->progress.fraction = 1.0;
                        state->progress.stage.clear();
                        state->value.emplace(std::move(*value));
                    } else {
                        state->status = JobStatus::Failed;
                        state->error = failure.empty() ? "task failed" : std::move(failure);
                    }
                }
                if (state->completion_signal) state->completion_signal();
            });
        } catch (const std::exception& error) {
            std::lock_guard lock(state_->mutex);
            if (state_->generation == generation) {
                state_->status = JobStatus::Failed;
                state_->error = std::string("failed to start worker: ") + error.what();
            }
            return false;
        } catch (...) {
            std::lock_guard lock(state_->mutex);
            if (state_->generation == generation) {
                state_->status = JobStatus::Failed;
                state_->error = "failed to start worker";
            }
            return false;
        }
        return true;
    }

    void cancel() {
        std::stop_source target;
        {
            std::lock_guard lock(state_->mutex);
            if (state_->status != JobStatus::Running && state_->status != JobStatus::Cancelling) return;
            state_->status = JobStatus::Cancelling;
            // Copy the run-owned stop source while holding the lock. A later
            // start replaces state_->stop with a fresh generation; requesting
            // this copy afterwards cannot affect that newer run.
            target = state_->stop;
        }
        target.request_stop();
    }

    JobSnapshot snapshot() const {
        std::lock_guard lock(state_->mutex);
        return {state_->status, state_->progress, state_->error};
    }

    bool running() const {
        const auto status = snapshot().status;
        return status == JobStatus::Running || status == JobStatus::Cancelling;
    }

    // Consumes the value of a successful run. Returns nullopt while idle/running,
    // after failure/cancellation, or after the result was already taken.
    std::optional<Value> take_result() {
        std::lock_guard lock(state_->mutex);
        if (state_->status != JobStatus::Succeeded || !state_->value) return std::nullopt;
        auto value = std::move(state_->value);
        state_->value.reset();
        return value;
    }

private:
    struct State {
        mutable std::mutex mutex;
        JobStatus status = JobStatus::Idle;
        JobProgress progress;
        std::optional<Value> value;
        std::string error;
        std::stop_source stop;
        std::uint64_t generation = 0;
        std::mutex completion_mutex;
        std::move_only_function<void() noexcept> completion_signal;
    };
    std::shared_ptr<State> state_;
    Lane lane_;
};

}