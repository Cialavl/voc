#include <torch/types.h>

#include <ATen/Functions.h>
#include <ATen/core/grad_mode.h>
#include <cctype>
#include <torch/cuda.h>

#include "parallel.h"
import std;

extern "C++" {
namespace voc::torch_backend {
void ReplicaGroup::begin_init(size_t rank) {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [&] { return next_init_ == rank || !failure_.empty(); });
    if (!failure_.empty()) throw std::runtime_error(failure_);
}

void ReplicaGroup::finish_init() {
    std::lock_guard lock(mutex_);
    ++next_init_;
    ready_.notify_all();
}

void ReplicaGroup::cancel(std::string reason) {
    std::lock_guard lock(mutex_);
    if (failure_.empty()) failure_ = reason.empty() ? "DDP 同步已取消" : std::move(reason);
    ready_.notify_all();
}

void ReplicaGroup::exchange(size_t rank, const std::vector<torch::Tensor>& parameters, bool gradients) try {
    std::unique_lock lock(mutex_);
    if (!failure_.empty()) throw std::runtime_error(failure_);
    const auto generation = generation_;
    if (!arrived_) gradients_ = gradients;
    if (gradients_ != gradients) throw std::runtime_error("DDP 各 rank 的梯度同步顺序不一致");
    slots_.at(rank) = parameters;
    if (++arrived_ != size()) {
        ready_.wait(lock, [&] { return generation != generation_ || !failure_.empty(); });
        if (!failure_.empty()) throw std::runtime_error(failure_);
        return;
    }
    at::NoGradGuard no_grad;
    for (const auto& tensors : slots_)
        if (tensors.size() != parameters.size()) throw std::runtime_error("DDP 各 rank 的参数数量不同");
    for (size_t i = 0; i < parameters.size(); ++i) {
        auto& leader = slots_[0][i];
        torch::Tensor value;
        for (auto& tensors : slots_) {
            auto& param = tensors[i];
            if (param.sizes() != leader.sizes() || param.scalar_type() != leader.scalar_type())
                throw std::runtime_error("DDP 参数形状或精度不一致");
            if (gradients && param.grad().defined()) {
                // Keep the reduction on rank zero. The first contribution must own
                // its storage so that accumulation never mutates a live gradient.
                const auto contribution = param.grad().detach();
                if (!value.defined()) value = contribution.to(leader.options(), false, true);
                else value.add_(contribution.to(leader.device()));
            }
        }
        if (gradients) {
            if (!value.defined()) continue;  // unused by every rank
            value.div_(static_cast<double>(size()));
        } else value = leader.detach();
        for (size_t r = gradients ? 0 : 1; r < size(); ++r) {
            auto& param = slots_[r][i];
            if (!gradients) param.copy_(value);
            else if (param.grad().defined()) param.mutable_grad().copy_(value);
            else param.mutable_grad() = value.to(param.options(), false, true);
        }
    }
    for (auto& tensors : slots_) tensors.clear();
    arrived_ = 0;
    ++generation_;
    ready_.notify_all();
} catch (const std::exception& error) {
    // 函数体内的锁已释放。任一副本失败时，唤醒本轮还在等待的其他副本。
    cancel(error.what());
    throw;
} catch (...) {
    cancel("DDP 同步失败");
    throw;
}

std::vector<torch::Device> parse_training_devices(std::string_view value) {
    if (value.empty()) throw std::invalid_argument("训练设备列表为空");
    std::vector<torch::Device> devices;
    if (value == "all") {
        const auto count = torch::cuda::device_count();
        if (count < 2) throw std::invalid_argument("同步多卡训练需要至少两张 CUDA 显卡");
        for (size_t i = 0; i < count; ++i) devices.emplace_back(torch::kCUDA, static_cast<c10::DeviceIndex>(i));
        return devices;
    }
    const bool numeric_list = std::ranges::all_of(value, [](unsigned char c) {
        return std::isdigit(c) || c == '-' || c == ',';
    });
    for (;;) {
        const auto end = value.find_first_of(numeric_list ? ",-" : ",");
        const auto field = value.substr(0, end);
        if (field.empty()) throw std::invalid_argument("训练设备列表有空项");
        std::string name(field);
        if (numeric_list) name = "cuda:" + name;
        if (name == "cuda") name = "cuda:0";
        if (name != "cpu" && !name.starts_with("cuda:")) throw std::invalid_argument("训练设备须为 cpu 或 cuda:N");
        const torch::Device device(name);
        if (device.is_cuda() && (device.index() < 0 || device.index() >= torch::cuda::device_count()))
            throw std::invalid_argument("CUDA 训练设备不可用：" + name);
        if (std::ranges::find(devices, device) != devices.end()) throw std::invalid_argument("DDP 设备重复：" + name);
        devices.push_back(device);
        if (end == std::string_view::npos) break;
        value.remove_prefix(end+1);
    }
    return devices;
}

} // namespace voc::torch_backend
} // extern "C++"
