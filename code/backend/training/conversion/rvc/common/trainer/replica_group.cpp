module;
#include <torch/types.h>

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Functions.h>
#include <ATen/core/grad_mode.h>
#include <cctype>
#include <torch/cuda.h>

module rvc.training.parallel;
import std;
import rvc.training.api;

extern "C++" {
namespace rvc::train::detail {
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
    if (failure_.empty()) failure_ = std::move(reason);
    ready_.notify_all();
}

void ReplicaGroup::exchange(size_t rank, const std::vector<torch::Tensor>& parameters, bool gradients) {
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
                // Blocking copies through host memory also support adapters without P2P access.
                const auto contribution = param.grad().detach().cpu();
                if (!value.defined()) value = contribution.clone();
                else value.add_(contribution);
            }
        }
        if (gradients) {
            if (!value.defined()) continue;  // unused by every rank
            value.div_(static_cast<double>(size()));
        } else value = leader.detach().cpu();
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
}

BucketSampler::BucketSampler(const std::vector<int64_t>& lengths, size_t ranks, size_t local_batch)
    : buckets_(8), ranks_(ranks), batch_(local_batch) {
    if (!ranks || !local_batch) throw std::invalid_argument("DDP rank 或 batch 为零");
    for (size_t i = 0; i < lengths.size(); ++i) {
        auto length = lengths[i];
        if (length > 100 && length <= 900) buckets_[(length-101)/100].push_back(i);
    }
    std::erase_if(buckets_, [](const auto& bucket) { return bucket.empty(); });
    const size_t global = ranks * batch_;
    for (const auto& bucket : buckets_) steps_ += (bucket.size() + global - 1) / global;
    if (!steps_) throw std::invalid_argument("DDP 分桶没有长度在 (100, 900] 的训练样本");
}

std::vector<size_t> BucketSampler::order(size_t rank, int epoch) const {
    auto gen = at::detail::createCPUGenerator(static_cast<uint64_t>(epoch));
    std::vector<size_t> local;
    const size_t global = ranks_*batch_;
    for (const auto& bucket : buckets_) {
        const auto permutation = at::randperm(static_cast<int64_t>(bucket.size()), gen, torch::kLong);
        const auto* indices = permutation.data_ptr<int64_t>();
        const size_t padded = (bucket.size() + global - 1) / global * global;
        for (size_t i=rank; i<padded; i+=ranks_) local.push_back(bucket[indices[i%bucket.size()]]);
    }
    const auto permutation = at::randperm(static_cast<int64_t>(steps_), gen, torch::kLong);
    std::vector<size_t> result;
    result.reserve(local.size());
    for (size_t i=0; i<steps_; ++i) {
        auto begin = local.begin() + permutation.data_ptr<int64_t>()[i] * batch_;
        result.insert(result.end(), begin, begin+batch_);
    }
    return result;
}
} // namespace rvc::train::detail

namespace rvc::train {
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

} // namespace rvc::train
} // extern "C++"
