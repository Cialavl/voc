#pragma once
// 音色工厂：把 vocsp 的生成流水线放到后台线程，事件排队回 UI 线程。
// 与 tvlib::Runner 同一套模式（日志 / 进度 / 汇总三类事件 + std::stop_token 取消）。
#include "lib/workflows/workshop/voice_export/vocsp.h"

#include <atomic>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace voc {

struct FactoryLine {
    std::string text;
    int level = 0;   // 与日志页一致的级别：0 普通 1 阶段 2 步进 3 警告 4 错误 5 成功
};

struct FactoryProgress {
    int done = 0;
    int total = 0;
    std::string character;
};

class FactoryRunner {
public:
    FactoryRunner() = default;
    ~FactoryRunner();
    FactoryRunner(const FactoryRunner&) = delete;
    FactoryRunner& operator=(const FactoryRunner&) = delete;

    bool start(const vocsp::Options& options);
    void cancel();
    bool running() const { return running_.load(std::memory_order_acquire); }

    std::vector<FactoryLine> drain_lines();
    bool take_progress(FactoryProgress& out);   // 有新进度时返回 true
    std::vector<vocsp::PartialCut> take_partials();   // 取走本帧新到的流式区间
    bool take_summary(vocsp::Summary& out);     // 完成时取一次

private:
    void run(vocsp::Options options, std::stop_token token);
    void push(vocsp::Level level, std::string text);

    std::thread thread_;
    std::stop_source stop_;
    mutable std::mutex mutex_;
    std::vector<FactoryLine> lines_;
    FactoryProgress progress_;
    bool has_progress_ = false;
    std::vector<vocsp::PartialCut> partials_;
    vocsp::Summary summary_;
    bool has_summary_ = false;
    std::atomic<bool> running_{false};
};

} // namespace voc
