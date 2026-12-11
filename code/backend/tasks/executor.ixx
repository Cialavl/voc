export module voc.executor;
import std;

export namespace voc::tasks {

// One serial lane per independently refreshable resource. Submitting replaces
// queued work. A running operation may observe its stop token between I/O calls.
struct Executor {
    using Operation = std::function<void(std::stop_token)>;

    void submit(Operation operation) {
        {
            std::lock_guard lock(mutex_);
            if (!worker_.joinable())
                worker_ = std::jthread([this] { run(); });
            current_.request_stop();
            pending_ = std::move(operation);
            cancel_pending_ = false;
        }
        changed_.notify_one();
    }

    void cancel() {
        std::lock_guard lock(mutex_);
        current_.request_stop();
        if (pending_)
            cancel_pending_ = true;
    }

    ~Executor() {
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
            pending_ = {};
            current_.request_stop();
        }
        changed_.notify_one();
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    Operation pending_;
    std::stop_source current_;
    bool closing_ = false;
    bool cancel_pending_ = false;
    std::jthread worker_;

    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [this] { return closing_ || pending_; });
            if (closing_)
                return;
            auto work = std::exchange(pending_, {});
            current_ = std::stop_source{};
            if (std::exchange(cancel_pending_, false))
                current_.request_stop();
            auto token = current_.get_token();
            lock.unlock();
            work(token);
            lock.lock();
        }
    }
};

} // namespace voc::tasks
