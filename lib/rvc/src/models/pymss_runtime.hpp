#pragma once
#include "rvc/models/roformer.hpp"
#include "rvc/io/native_process.hpp"
#include <mutex>

namespace rvc::models {
class PymssRuntime {
  public:
    static std::filesystem::path executable();
    PymssRuntime(std::filesystem::path exe, const std::filesystem::path &weights,
                 const std::filesystem::path &config, const torch::Device &device, const RoformerOptions &options,
                 bool legacy = false);
    std::vector<RoformerStem> separate(const torch::Tensor &input, std::stop_token stop,
                                       const std::function<void(float)> &progress);
    int sample_rate() const { return rate_; }
    const std::vector<std::string> &instruments() const { return stems_; }

  private:
    void start();
    std::filesystem::path exe_;
    std::wstring arguments_;
    std::vector<char> settings_;
    std::unique_ptr<io::NativeProcess> process_;
    std::mutex mutex_;
    std::vector<std::string> stems_;
    int rate_ = 0;
};
} // namespace rvc::models
