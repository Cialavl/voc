#pragma once

#include <optional>
#include <string>
#include <string_view>

// Private host-side device/recovery state for the auxiliary ASR plugin. Kept
// header-only so explicit-CUDA vs automatic fallback rules are testable without
// loading Torch/CUDA modules.
namespace voc::inference::auxiliary_detail {

enum class DeviceMode { Cpu, Automatic, Cuda };

inline std::optional<DeviceMode> parse_device_mode(std::string_view device) noexcept {
    if (device == "cpu") return DeviceMode::Cpu;
    if (device == "auto") return DeviceMode::Automatic;
    if (device == "cuda") return DeviceMode::Cuda;
    return std::nullopt;
}

// Tracks whether a plugin session is active and whether losing it may fall back
// to the CPU implementation. Automatic mode may always fall back. Explicit CUDA
// never may: once its handle is lost, the failure reason stays latched until a
// new plugin session is created successfully.
class SessionState {
public:
    explicit SessionState(DeviceMode mode) noexcept : mode_(mode) {}

    DeviceMode mode() const noexcept { return mode_; }
    bool automatic() const noexcept { return mode_ == DeviceMode::Automatic; }
    bool wants_plugin() const noexcept { return mode_ != DeviceMode::Cpu; }
    bool plugin_active() const noexcept { return active_; }
    bool cpu_fallback_allowed() const noexcept { return mode_ != DeviceMode::Cuda; }
    const std::string& failure() const noexcept { return failure_; }

    void mark_created() noexcept {
        active_ = true;
        failure_.clear();
    }

    // The plugin handle is gone (creation failed, automatic-mode inference error,
    // or a cancelled session was retired and its rebuild failed).
    void mark_unavailable(std::string_view reason) {
        active_ = false;
        if (mode_ == DeviceMode::Cuda) {
            failure_ = reason.empty() ? std::string("显式 CUDA 语音会话不可用") : std::string(reason);
        } else {
            failure_.clear();
        }
    }

private:
    DeviceMode mode_;
    bool active_ = false;
    std::string failure_;
};

} // namespace voc::inference::auxiliary_detail
