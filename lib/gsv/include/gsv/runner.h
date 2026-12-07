// ============================================================================
// gsv/runner.h —— 后台推理线程封装（GUI 主线程只消费事件）
//
// Runner 内部持有 gsv::Engine：同一进程里连续生成时模型只加载一次。
// 用法：
//   runner.load(request);                    // 后台加载，事件里收 Stage/Log
//   runner.prepare_reference(request);       // 后台参考音编码
//   runner.start(request);                   // 后台生成（阻塞式 或 流式）
//   for (auto& ev : runner.drain()) { ... }  // 主线程渲染进度/播放流式音频
// ============================================================================
#pragma once

#include "gsv/engine.h"
#include "gsv/tts.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace gsv {

struct Event {
    enum class Kind { Log, Stage, Plan, Chunk, Audio, Saved, Finished };
    Kind kind = Kind::Log;
    Level level = Level::Info;   // Log
    Stage stage = Stage::Idle;   // Stage
    std::string text;            // Log / Finished（错误信息）
    int chunk_index = 0;         // Chunk：1 起
    int chunk_count = 0;         // Plan / Chunk
    double seconds = 0.0;        // Plan：预计时长；Chunk：本段时长；Saved：时长
    bool ok = false;             // Finished
    bool cancelled = false;      // Finished
    std::vector<std::int16_t> samples;  // Audio：48 kHz 单声道 PCM
    int sample_rate = 48000;            // Audio
    bool last = false;                  // Audio：最后一块
};

class Runner {
public:
    Runner() = default;
    ~Runner();
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    // 后台加载模型；已在忙时返回 false。完成推 Finished（load 语义）
    bool load(const Request& request);
    bool load_with_weights(const Request& request, const WeightSources& weights);
    // 后台准备参考音（要求模型已加载）
    bool prepare_reference(const Request& request);
    // 后台生成（阻塞式写 wav；request 里无额外流式开关，流式请用 start_stream）
    bool start(const Request& request);
    // 后台流式生成：每块音频推 Event::Kind::Audio
    bool start_stream(const Request& request);
    bool start_stream(const Request& request, bool semantic);
    // 后台分段返回（官方 TTS.run(return_fragment=True) 语义）：按文本段分组，每段完成推一次
    // Event::Kind::Audio（48 kHz PCM；组内 batch_size>1 时组完成后一次推完）；last=true 表示结束。
    // parallel_infer=false 时组内逐段串行（官方 parallel_infer 语义）；batch 图缺失时自动串行。
    bool start_fragment(const Request& request, bool parallel_infer = true);

    std::vector<Event> drain();   // 主线程取事件
    void cancel();                // 协作式取消（在段边界生效）
    void reset();                 // 取消在途任务并释放模型
    bool running() const;
    bool loading() const;
    bool busy() const;
    bool loaded() const;
    bool reference_ready() const;
    Result result() const;

private:
    void run_load(const Request& request, const WeightSources& weights);
    void run_prepare(Request request);
    void run_generate(Request request, bool streaming, bool semantic = false);
    void run_fragment(Request request, bool parallel_infer);
    void push(Event event);
    Events make_events(bool streaming);

    std::thread thread_;
    std::stop_source stop_;
    mutable std::mutex mutex_;
    std::deque<Event> queue_;
    Result result_{};
    std::atomic<bool> running_{false};
    std::atomic<bool> loading_{false};
    Engine engine_;
};

}  // namespace gsv
