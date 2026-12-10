#pragma once
// 推理线程封装：在后台跑 tvlib 的常驻引擎，把回调事件排队交给 UI / 主线程消费。
//
// Runner 内部持有一个 tvlib::Engine：同一个进程里连续生成时，模型只在第一次运行时加载，
// 之后的运行直接复用（音色变化时只重新编码参考音）。
#include "tvlib/engine.h"
#include "tvlib/tts.h"

#include <atomic>
#include <deque>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace tvlib {

struct Event {
    enum class Kind { Log, Stage, Step, Plan, Chunk, Saved, Finished, Loaded };
    Kind        kind      = Kind::Log;
    Level       level     = Level::Info;    // Log
    Stage       stage     = Stage::Idle;    // Stage
    std::string text;                       // Log：日志行；Saved：wav 路径；Finished：错误信息
    int         step      = 0;              // Step：当前步（1 起）
    int         total     = 0;              // Step：总步数
    int         chunks    = 0;              // Plan：总段数；Chunk：总段数
    int         chunk     = 0;              // Chunk：当前段（1 起）
    double      seconds   = 0.0;            // Step：单步耗时；Saved：音频时长；
                                            // Plan：预计总时长；Chunk：本段预计时长
    bool        ok        = false;          // Finished
    bool        cancelled = false;          // Finished
};

struct Runner {
    Runner() = default;
    ~Runner();
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    // 只加载模型 / 编码音色（几十秒），不生成；已在忙时返回 false。
    // 完成时推一个 Event::Kind::Loaded（ok/cancelled/text=错误信息）。
    bool load(const Request& request);
    bool load(const Request& request, bool discard_previous);
    bool release_async();

    // 启动一次生成；已在忙时返回 false。
    // 要求模型/音色已由 load() 加载；与已加载状态不一致时结果直接报错（不会偷偷加载）。
    bool start(const Request& request);
    // 取走自上次调用以来的事件（主线程调用）
    std::vector<Event> drain();
    // 协作式取消：在下一个检查点（每步之间）退出，不会强杀
    void cancel();

    // 丢弃已加载的模型（换模型、或想立刻回收内存时调用）。
    // 若正在运行，会先取消并等在途的生成线程结束。
    void reset();

    bool running() const { return running_.load(std::memory_order_acquire); }
    bool loading() const { return loading_.load(std::memory_order_acquire); }
    bool busy() const { return running() || loading(); }
    bool loaded() const { return engine_.loaded(); }
    Result result() const;

private:
    void run(Request request, std::stop_token token);
    void load_run(Request request, std::stop_token token, bool discard_previous);
    Events make_events();
    void push(Event event);

    std::thread       thread_;
    std::stop_source  stop_;
    mutable std::mutex mutex_;
    std::deque<Event> queue_;
    Result            result_{};
    std::atomic<bool> running_{false};
    std::atomic<bool> loading_{false};
    Engine            engine_;   // 常驻：跨多次 start() 复用已加载的模型
};

} // namespace tvlib
