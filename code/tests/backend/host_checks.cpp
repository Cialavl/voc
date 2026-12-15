#include "../../backend/inference/service/inference/whisper/detail/token_capacity.h"
#include "../../backend/inference/service/inference/funasr/auxiliary_state.h"

#include <cstdint>
#include <limits>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace voc::whisper::client::detail;
using namespace voc::inference::auxiliary_detail;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void check_token_capacity_rules() {
    static_assert(kAbiTextBufferTooSmall == -4);
    static_assert(kAbiTokenBufferTooSmall == -5);
    static_assert(kAbiTextBufferTooSmall != kAbiTokenBufferTooSmall);
    static_assert(kInitialTokenCapacity == 8192);
    static_assert(kMaxTokenCapacity >= kInitialTokenCapacity);
    static_assert(kMaxTokenCapacity <= std::numeric_limits<int>::max() / 2);
    static_assert(kMaxTokenGrowthRetries >= 1);
    static_assert(kMaxTokenCapacity == 1 << 18);
    static_assert(kMaxTokenGrowthRetries == 3);

    // Normal growth: at least the reported required count and at least 2x the
    // failed capacity, clamped to the hard cap.
    {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, 9000, 0);
        require(plan.retry && plan.next_capacity == 16384 && plan.error.empty(),
                "9000 tokens should grow 8192 to the doubled capacity");
    }
    {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, kInitialTokenCapacity + 1, 0);
        require(plan.retry && plan.next_capacity == 16384, "just-over-capacity should double");
    }
    {
        const auto plan = plan_token_capacity_retry(16384, 20000, 1);
        require(plan.retry && plan.next_capacity == 32768, "second growth should double to 32768");
    }
    {
        const auto plan = plan_token_capacity_retry(16384, 32769, 0);
        require(plan.retry && plan.next_capacity == 32769, "required count above the doubled size must be honored");
    }
    {
        const auto plan = plan_token_capacity_retry(1, 2, 0);
        require(plan.retry && plan.next_capacity == 2, "small valid capacities should grow to required");
    }
    {
        const auto plan = plan_token_capacity_retry(0, 1, 0);
        require(plan.retry && plan.next_capacity == 1, "zero current capacity should grow to required");
    }
    {
        const auto plan = plan_token_capacity_retry(kMaxTokenCapacity / 2, kMaxTokenCapacity, 0);
        require(plan.retry && plan.next_capacity == kMaxTokenCapacity, "growth should clamp at the hard cap");
        require(plan.next_capacity <= std::numeric_limits<int>::max(), "next capacity must fit int");
    }

    // Invalid or non-advancing reports must fail closed instead of looping.
    for (const int invalid : {0, -1, -100, kInitialTokenCapacity - 1, kInitialTokenCapacity}) {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, invalid, 0);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(),
                "required count that does not exceed current capacity must not retry");
    }
    {
        const auto plan = plan_token_capacity_retry(-1, 9000, 0);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(), "negative capacity must not retry");
    }
    {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, 9000, -1);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(), "negative retry count must not retry");
    }

    // Hard cap and int overflow guards.
    {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, kMaxTokenCapacity + 1, 0);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(), "over-cap requirement must not retry");
        require(plan.error.find(std::to_string(kMaxTokenCapacity + 1)) != std::string::npos,
                "over-cap error should report the requested count");
        require(plan.error.find("上限") != std::string::npos, "over-cap error should name the limit");
    }
    {
        const auto plan = plan_token_capacity_retry(kInitialTokenCapacity, std::numeric_limits<int>::max(), 0);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(), "INT_MAX requirement must be rejected at the cap");
    }
    {
        const auto plan = plan_token_capacity_retry(std::numeric_limits<int>::max() - 1,
                                                    std::numeric_limits<int>::max(), 0);
        require(!plan.retry && plan.next_capacity == 0 && !plan.error.empty(),
                "near-INT_MAX values must fail safely without overflow");
    }

    // Retry budget bounds nondeterministic/protocol-looping plugins.
    {
        const auto last = plan_token_capacity_retry(65536, 70000, kMaxTokenGrowthRetries - 1);
        require(last.retry && last.next_capacity == 131072, "last allowed retry should still grow");
    }
    {
        const auto exhausted = plan_token_capacity_retry(65536, 70000, kMaxTokenGrowthRetries);
        require(!exhausted.retry && exhausted.next_capacity == 0 && !exhausted.error.empty(),
                "exhausted retry budget must stop");
        require(exhausted.error.find("重试") != std::string::npos, "exhausted error should mention retries");
        require(exhausted.error.find("70000") != std::string::npos, "exhausted error should report required count");
    }

    // A deterministic required count is always reached in at most one retry
    // (because next_capacity >= required), well inside the retry budget.
    constexpr int required = 70000;
    int capacity = kInitialTokenCapacity;
    int retries = 0;
    while (capacity < required) {
        const auto plan = plan_token_capacity_retry(capacity, required, retries);
        require(plan.retry, "deterministic required count should be retryable");
        require(plan.next_capacity > capacity && plan.next_capacity >= required &&
                    plan.next_capacity <= kMaxTokenCapacity,
                "growth plan must advance to at least required and stay under the cap");
        capacity = plan.next_capacity;
        ++retries;
        require(retries <= kMaxTokenGrowthRetries, "deterministic growth must stay inside the retry budget");
    }
    require(capacity == required && retries == 1, "required 70000 should be honored directly in one retry");
}

void check_auxiliary_device_state() {
    require(parse_device_mode("cpu") == DeviceMode::Cpu, "cpu should parse");
    require(parse_device_mode("auto") == DeviceMode::Automatic, "auto should parse");
    require(parse_device_mode("cuda") == DeviceMode::Cuda, "cuda should parse");
    require(!parse_device_mode("").has_value(), "empty device should be rejected");
    require(!parse_device_mode("gpu").has_value(), "unknown device should be rejected");
    require(!parse_device_mode("CUDA").has_value(), "device matching stays case-sensitive");

    {
        SessionState cpu(DeviceMode::Cpu);
        require(cpu.mode() == DeviceMode::Cpu && !cpu.automatic() && !cpu.wants_plugin(), "cpu mode flags wrong");
        require(!cpu.plugin_active() && cpu.cpu_fallback_allowed() && cpu.failure().empty(), "cpu initial state wrong");
        cpu.mark_unavailable("ignored");
        require(cpu.cpu_fallback_allowed() && cpu.failure().empty(), "cpu fallback must not latch plugin errors");
    }
    {
        SessionState automatic(DeviceMode::Automatic);
        require(automatic.automatic() && automatic.wants_plugin() && automatic.cpu_fallback_allowed(),
                "automatic mode should want the plugin and allow CPU fallback");
        require(!automatic.plugin_active() && automatic.failure().empty(), "automatic initial state wrong");
        automatic.mark_created();
        require(automatic.plugin_active() && automatic.failure().empty(), "automatic create should activate plugin");
        automatic.mark_unavailable("重建失败");
        require(!automatic.plugin_active() && automatic.failure().empty() && automatic.cpu_fallback_allowed(),
                "automatic mode may fall back to CPU after rebuild failure without latching an error");
        automatic.mark_created();
        require(automatic.plugin_active() && automatic.failure().empty(), "automatic recovery should clear state");
    }
    {
        SessionState cuda(DeviceMode::Cuda);
        require(cuda.mode() == DeviceMode::Cuda && !cuda.automatic() && cuda.wants_plugin(), "cuda mode flags wrong");
        require(!cuda.plugin_active() && !cuda.cpu_fallback_allowed() && cuda.failure().empty(),
                "explicit CUDA must never allow CPU fallback, even initially");
        cuda.mark_created();
        require(cuda.plugin_active() && cuda.failure().empty(), "explicit CUDA create should activate");
        require(!cuda.cpu_fallback_allowed(), "explicit CUDA remains non-fallback while active");
        cuda.mark_unavailable("CUDA 语音会话重建失败：CUDA out of memory");
        require(!cuda.plugin_active(), "failed rebuild must retire explicit CUDA handle");
        require(!cuda.cpu_fallback_allowed(), "explicit CUDA must stay blocked from CPU after failed rebuild");
        require(!cuda.failure().empty() && cuda.failure().find("重建失败") != std::string::npos &&
                    cuda.failure().find("out of memory") != std::string::npos,
                "failed rebuild reason must be latched");
        const auto latched = cuda.failure();
        cuda.mark_unavailable("");
        require(!cuda.failure().empty(), "explicit CUDA failure latch must never become empty");
        cuda.mark_created();
        require(cuda.plugin_active() && cuda.failure().empty() && cuda.failure() != latched,
                "successful rebuild should clear the latched failure");
        cuda.mark_unavailable("未找到可用的 CUDA 设备");
        require(!cuda.cpu_fallback_allowed() && !cuda.failure().empty(),
                "initial explicit CUDA create failure should latch too");
    }
}

} // namespace

int main() {
    try {
        check_token_capacity_rules();
        check_auxiliary_device_state();
        std::println("backend.host_checks passed: token capacity growth/failure rules and auxiliary explicit CUDA rebuild state");
        return 0;
    } catch (const std::exception& failure) {
        std::println(stderr, "backend.host_checks failed: {}", failure.what());
        return 1;
    }
}
