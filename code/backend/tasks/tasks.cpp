import std;
import voc.tasks.tasks;

import voc.executor;

namespace voc::tasks {
struct Lane::Impl {
    Executor executor;
};
Lane::Lane() : impl_(std::make_unique<Impl>()) {}
Lane::~Lane() = default;
void Lane::cancel() { impl_->executor.cancel(); }
void Lane::submit(std::function<void(std::stop_token)> work) { impl_->executor.submit(std::move(work)); }
} // namespace voc::tasks
