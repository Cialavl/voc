export module gsv.time;
import std;

// ============================================================================
// gsv_cpp —— src/core/time.hpp
// 计时器（std::chrono::steady_clock；只做秒级统计，够用）
// ============================================================================

export namespace gsv::core {

class Stopwatch {
public:
    Stopwatch() = default;

    // 距上一次重置（或创建）经过的秒数
    [[nodiscard]] double elapsed() const {
        const Clock::time_point now = Clock::now();
        return std::chrono::duration<double>(now - start_).count();
    }

    // 返回本次经过时间并重新开始计时
    double restart() {
        const Clock::time_point now = Clock::now();
        const double seconds = std::chrono::duration<double>(now - start_).count();
        start_ = now;
        return seconds;
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_ = Clock::now();
};

}  // namespace gsv::core
