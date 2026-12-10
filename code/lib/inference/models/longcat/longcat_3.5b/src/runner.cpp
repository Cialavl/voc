#include "tvlib/runner.h"

#include <exception>
#include <iterator>
#include <string_view>
#include <utility>

namespace tvlib {

Runner::~Runner() {
    // 取消后最多等一个采样步（数秒）；不 detach，避免对象析构后线程还在写
    cancel();
    if (thread_.joinable()) thread_.join();
}

Result Runner::result() const {
    std::lock_guard lock(mutex_);
    return result_;
}

bool Runner::start(const Request& request) {
    if (busy()) return false;
    if (thread_.joinable()) thread_.join();   // 回收上一轮线程

    {
        std::lock_guard lock(mutex_);
        queue_.clear();
        result_ = Result{};
    }
    stop_ = std::stop_source{};
    const auto token = stop_.get_token();
    // 先置位再起线程：工作线程可能立刻结束，晚置位会把 running_ 永远卡在 true
    running_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread(&Runner::run, this, request, token);
    } catch (const std::exception&) {
        running_.store(false, std::memory_order_release);
        return false;   // 线程创建失败（内存/句柄耗尽），交由调用方提示
    }
    return true;
}

void Runner::reset() {
    cancel();
    if (thread_.joinable()) thread_.join();
    engine_.unload();
    running_.store(false, std::memory_order_release);
    loading_.store(false, std::memory_order_release);
}

void Runner::push(Event event) {
    std::lock_guard lock(mutex_);
    queue_.push_back(std::move(event));
}

std::vector<Event> Runner::drain() {
    std::vector<Event> out;
    std::lock_guard lock(mutex_);
    out.assign(std::make_move_iterator(queue_.begin()), std::make_move_iterator(queue_.end()));
    queue_.clear();
    return out;
}

void Runner::cancel() { stop_.request_stop(); }

Events Runner::make_events() {
    Events events;
    events.log = [this](Level level, std::string_view line) {
        Event e;
        e.kind = Event::Kind::Log;
        e.level = level;
        e.text = std::string(line);
        push(std::move(e));
    };
    events.stage = [this](Stage stage) {
        Event e;
        e.kind = Event::Kind::Stage;
        e.stage = stage;
        push(std::move(e));
    };
    events.step = [this](int step, int total, double seconds) {
        Event e;
        e.kind = Event::Kind::Step;
        e.step = step;
        e.total = total;
        e.seconds = seconds;
        push(std::move(e));
    };
    events.plan = [this](int chunks, double total_seconds) {
        Event e;
        e.kind = Event::Kind::Plan;
        e.chunks = chunks;
        e.seconds = total_seconds;
        push(std::move(e));
    };
    events.chunk = [this](int index, int count, double seconds) {
        Event e;
        e.kind = Event::Kind::Chunk;
        e.chunk = index;
        e.chunks = count;
        e.seconds = seconds;
        push(std::move(e));
    };
    events.saved = [this](std::string_view wav, double seconds) {
        Event e;
        e.kind = Event::Kind::Saved;
        e.text = std::string(wav);
        e.seconds = seconds;
        push(std::move(e));
    };
    return events;
}

bool Runner::release_async() {
    if (busy()) return false;
    if (thread_.joinable()) thread_.join();
    loading_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread([this] {
            engine_.unload();
            loading_.store(false, std::memory_order_release);
        });
    } catch (const std::exception&) {
        loading_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

bool Runner::load(const Request& request) { return load(request, false); }
bool Runner::load(const Request& request, bool discard_previous) {
    if (busy()) return false;
    if (thread_.joinable()) thread_.join();   // 回收上一轮线程
    {
        std::lock_guard lock(mutex_);
        queue_.clear();
        result_ = Result{};
    }
    stop_ = std::stop_source{};
    const auto token = stop_.get_token();
    loading_.store(true, std::memory_order_release);
    try {
        thread_ = std::thread(&Runner::load_run, this, request, token, discard_previous);
    } catch (const std::exception&) {
        loading_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

void Runner::load_run(Request request, std::stop_token token, bool discard_previous) {
    Events events = make_events();
    Status status;
    try {
        if (discard_previous) engine_.unload();
        status = engine_.load(request.models_dir, request.voice_dir, events, token, request.encoder);
    } catch (const std::exception& e) {
        status.ok = false;
        status.error = e.what();
    } catch (...) {
        status.ok = false;
        status.error = "未知异常";
    }

    Event done;
    done.kind = Event::Kind::Loaded;
    done.ok = status.ok;
    done.cancelled = status.cancelled;
    done.text = status.error;
    push(std::move(done));

    loading_.store(false, std::memory_order_release);
}

void Runner::run(Request request, std::stop_token token) {
    Events events = make_events();

    Result result;
    try {
        // 常驻引擎：模型/音色必须在 load() 之后（不会在这里偷偷加载）
        result = engine_.generate(request, events, token);
    } catch (const std::exception& e) {
        result.ok = false;
        result.error = e.what();
    } catch (...) {
        result.ok = false;
        result.error = "未知异常";
    }
    {
        std::lock_guard lock(mutex_);
        result_ = result;
    }

    Event finished;
    finished.kind = Event::Kind::Finished;
    finished.ok = result.ok;
    finished.cancelled = result.cancelled;
    finished.text = result.error;
    finished.seconds = result.seconds;
    push(std::move(finished));

    running_.store(false, std::memory_order_release);
}

} // namespace tvlib
