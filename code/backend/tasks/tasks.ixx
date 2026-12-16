export module voc.tasks.tasks;
import std;

export extern "C++" {

namespace voc::tasks {

struct Lane {
    Lane();
    ~Lane();
    void cancel();
    void submit(std::function<void(std::stop_token)> work);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// submit() and poll() belong to the owning controller thread. Only the newest
// request can publish a value or an exception. Destruction cancels and joins.
template <class Value> struct Latest {
    using Outcome = std::pair<std::optional<Value>, std::exception_ptr>;

    template <class Work> void submit(Work work) {
        std::lock_guard lock(mutex_);
        const auto generation = ++generation_;
        result_.reset();
        lane_.submit([this, generation, work = std::move(work)](std::stop_token stop) mutable {
            Outcome outcome;
            try {
                outcome.first.emplace(work(stop));
            } catch (...) {
                outcome.second = std::current_exception();
            }
            std::lock_guard publish(mutex_);
            if (generation == generation_) {
                result_.emplace(std::move(outcome));
                if (signal_) signal_();
            }
        });
    }

    // 通知只投递唤醒消息，结果仍由拥有者在自己的线程取走。
    void set_completion_signal(std::move_only_function<void() noexcept> signal) {
        std::lock_guard lock(mutex_);
        signal_ = std::move(signal);
    }

    void cancel() {
        std::lock_guard lock(mutex_);
        ++generation_;
        result_.reset();
        lane_.cancel();
    }

    std::optional<Outcome> poll() {
        std::lock_guard lock(mutex_);
        return std::exchange(result_, std::nullopt);
    }

  private:
    std::mutex mutex_;
    unsigned long long generation_ = 0;
    std::optional<Outcome> result_;
    std::move_only_function<void() noexcept> signal_;
    Lane lane_; // join before destroying the mailbox
};

} // namespace voc::tasks

}
