#include "tvlib/tts.h"

#include "tvlib/engine.h"

#include "detail/backend.h"
#include "detail/synthesis.h"
#include "detail/text_norm.h"

#include "support/fsutil.h"

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tvlib {
namespace {

// 进程级缓存：每次 synthesize() 都新建 TorchBackend 意味着每次几十秒的冷启动，
// 对调用方是纯浪费。这里用「懒加载的单例 Engine + 互斥量」兜住：
//   * 同一个 models_dir / encoder / voice_dir 连续调用 → 只加载一次；
//   * 并发生成被串行化（推理本身就是重负载，多线程同时跑只会互相拖慢）；
//   * 有意不析构（leak on purpose）：Engine 里是 torch 张量，静态对象析构顺序
//     不可控，进程退出时留在那里由操作系统回收最安全。
struct Cache {
    std::mutex      mutex;
    std::unique_ptr<Engine> engine;
    std::atomic<bool> enabled{true};
};

Cache& cache() {
    static Cache* instance = new Cache();   // 故意不析构，见上
    return *instance;
}

} // namespace

double estimate_seconds(std::string_view text, double max_seconds) {
    return detail::text::approx_seconds(text, max_seconds);
}

void set_cache_enabled(bool enabled) {
    auto& c = cache();
    c.enabled.store(enabled, std::memory_order_release);
    if (!enabled) release_cache();
}

bool cache_enabled() { return cache().enabled.load(std::memory_order_acquire); }

void release_cache() {
    auto& c = cache();
    std::lock_guard lock(c.mutex);
    c.engine.reset();
}

Result synthesize(const Request& req, const Events& events, std::stop_token stop) {
    if (cache_enabled()) {
        auto& c = cache();
        std::lock_guard lock(c.mutex);
        if (!c.engine) c.engine = std::make_unique<Engine>();
        // Engine::synthesize 内部按需加载：参数没变就直接复用已加载的模型
        return c.engine->synthesize(req, events, stop);
    }

    // 缓存关闭：一次性语义，每次都重新加载（基准测试用）
    Result result;
    result.out_wav = req.out_wav;
    try {
        if (!detail::is_directory(req.models_dir))
            throw std::runtime_error("模型目录不存在：" + req.models_dir);
        if (!detail::is_directory(req.voice_dir))
            throw std::runtime_error("音色目录不存在：" + req.voice_dir);
        if (req.out_wav.empty()) throw std::runtime_error("输出路径为空");

        const auto backend = detail::make_backend();
        backend->initialize(req.models_dir, req.encoder, req.voice_dir, events, stop);
        if (stop.stop_requested()) {
            result.cancelled = true;
            result.error = "已取消";
            detail::report_stage(events, Stage::Cancelled);
            return result;
        }
        result = detail::run(*backend, req, events, stop);
    } catch (const std::exception& e) {
        result = Result{};
        result.out_wav = req.out_wav;
        result.error = e.what();
        detail::report(events, Level::Error, std::string("ERROR: ") + result.error);
        detail::report_stage(events, Stage::Failed);
    }
    return result;
}

} // namespace tvlib
