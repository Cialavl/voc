#pragma once

// 会话层逐项转换事件（线程局部观察者）——R04 逐项回调的无损数据源。
//
// 为什么不直接扩展 RvcOutcome/RvcConversionEvents：它们是 compute/rvc/contracts/service_api.ixx
// 的公共契约，不在本次 RVC ABI 修复的文件所有权内；而 RvcOutcome 只保留 out_paths/failures
// （失败项是拼接字符串、跳过项没有路径），无法无损回放 item_fn 需要的 index/input/output/status/error。
// 因此在转换会话实现内提供线程局部观察者：conversion_session.cpp 在每项处理完时同步通知，
// GPU 插件入口 conversion.cpp 设置观察者后转发给 C ABI 的 VocRvcGpuItemFn。未设置时零开销；
// 仅影响调用 run() 的当前线程，不改变任何公共类型或 RvcOutcome 结构。

#include <cstddef>
#include <string>

namespace voc {

struct RvcItemEvent {
    std::size_t index = 0;
    const std::string* input = nullptr;
    const std::string* output = nullptr;   // 最终输出路径（失败项为尝试写入的计划输出）
    int status = 0;                        // 0 = 成功，1 = 跳过（输出已存在且未覆盖），2 = 失败
    const std::string* error = nullptr;    // 失败原因（status=2 时非空）
};

using RvcItemObserver = void (*)(void* context, const RvcItemEvent& event);

struct RvcItemObserverState {
    RvcItemObserver observer = nullptr;
    void* context = nullptr;
};

inline thread_local RvcItemObserverState g_rvc_item_observer_state{};

/// 设置当前线程的观察者并返回先前值；传 {nullptr, nullptr} 清除。
inline RvcItemObserverState set_rvc_item_observer(RvcItemObserver observer, void* context) noexcept {
    RvcItemObserverState previous = g_rvc_item_observer_state;
    g_rvc_item_observer_state = RvcItemObserverState{observer, context};
    return previous;
}

inline void notify_rvc_item_observer(const RvcItemEvent& event) {
    if (g_rvc_item_observer_state.observer != nullptr) {
        g_rvc_item_observer_state.observer(g_rvc_item_observer_state.context, event);
    }
}

/// RAII：进入作用域设置观察者，退出（含异常）恢复先前观察者。
class RvcItemObserverGuard {
public:
    RvcItemObserverGuard(RvcItemObserver observer, void* context) noexcept
        : previous_(set_rvc_item_observer(observer, context)) {}
    ~RvcItemObserverGuard() { (void)set_rvc_item_observer(previous_.observer, previous_.context); }
    RvcItemObserverGuard(const RvcItemObserverGuard&) = delete;
    RvcItemObserverGuard& operator=(const RvcItemObserverGuard&) = delete;

private:
    RvcItemObserverState previous_;
};

} // namespace voc
