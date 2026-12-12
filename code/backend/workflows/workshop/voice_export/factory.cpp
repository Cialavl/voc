module;

module voc.workshop;
import std;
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

} // namespace

FactoryRunner::~FactoryRunner() {
    cancel();
    if (thread_.joinable()) thread_.join();
}

bool FactoryRunner::start(const vocsp::Options& options) {
    if (running_.load(std::memory_order_acquire)) return false;
    if (thread_.joinable()) thread_.join();

    {
        std::lock_guard lock(mutex_);
        lines_.clear();
        partials_.clear();
        has_progress_ = false;
        has_summary_ = false;
        summary_ = vocsp::Summary{};
    }

    stop_ = std::stop_source{};
    const auto token = stop_.get_token();
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread(&FactoryRunner::run, this, options, token);
    } catch (const std::exception&) {
        running_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

void FactoryRunner::cancel() { stop_.request_stop(); }

void FactoryRunner::push(vocsp::Level level, std::string text) {
    std::lock_guard lock(mutex_);
    lines_.push_back({std::move(text), to_log_level(level)});
    if (lines_.size() > 2000) lines_.erase(lines_.begin(), lines_.begin() + 500);
}

void FactoryRunner::run(vocsp::Options options, std::stop_token token) {
    vocsp::Events events;
    events.log = [this](vocsp::Level level, std::string_view text) {
        push(level, std::string(text));
    };
    events.progress = [this](int done, int total, std::string_view character) {
        std::lock_guard lock(mutex_);
        progress_.done = done;
        progress_.total = total;
        progress_.character = std::string(character);
        has_progress_ = true;
    };
    events.partial = [this](const vocsp::PartialCut& partial) {
        std::lock_guard lock(mutex_);
        partials_.push_back(partial);
        if (partials_.size() > 2000) partials_.erase(partials_.begin(), partials_.begin() + 500);
    };

    vocsp::Summary summary;
    try {
        summary = vocsp::generate(options, events, token);
    } catch (const std::exception& e) {
        summary.failed += 1;
        summary.errors.push_back(e.what());
        push(vocsp::Level::Error, std::string("生成失败：") + e.what());
    }

    {
        std::lock_guard lock(mutex_);
        summary.cancelled = token.stop_requested();
        summary_ = std::move(summary);
        has_summary_ = true;
    }
    running_.store(false, std::memory_order_release);
}

std::vector<FactoryLine> FactoryRunner::drain_lines() {
    std::lock_guard lock(mutex_);
    std::vector<FactoryLine> out;
    out.swap(lines_);
    return out;
}

bool FactoryRunner::take_progress(FactoryProgress& out) {
    std::lock_guard lock(mutex_);
    if (!has_progress_) return false;
    out = progress_;
    has_progress_ = false;
    return true;
}

std::vector<vocsp::PartialCut> FactoryRunner::take_partials() {
    std::lock_guard lock(mutex_);
    std::vector<vocsp::PartialCut> out;
    out.swap(partials_);
    return out;
}

bool FactoryRunner::take_summary(vocsp::Summary& out) {
    std::lock_guard lock(mutex_);
    if (!has_summary_) return false;
    out = std::move(summary_);
    has_summary_ = false;
    return true;
}

} // namespace voc
} // extern "C++"
