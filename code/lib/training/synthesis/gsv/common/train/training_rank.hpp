#pragma once

#include "replica_group.hpp"
#include "train/amp.hpp"
#include "core/log.hpp"
#include <c10/core/DeviceGuard.h>
#include "train/training_control.hpp"
#include <ATen/Context.h>
#include <algorithm>
#include <thread>

namespace gsv::train {
struct TrainingRank {
    rvc::train::detail::ReplicaGroup* group = nullptr;
    size_t index = 0;
    torch::Device device = torch::kCPU;

    void initialize(const std::vector<torch::Tensor>& params) const {
        if (!group) return;
        group->finish_init();
        group->exchange(index, params, false);
    }
    void gradients(const std::vector<torch::Tensor>& params) const {
        if (group) group->exchange(index, params, true);
    }
    void seed_device(uint64_t seed) const {
        auto generator = at::globalContext().defaultGenerator(device);
        std::lock_guard lock(generator.mutex());
        generator.set_current_seed(seed + index);
    }
    // DistributedSampler pads by repeating the first indices, then selects rank::world.
    std::vector<size_t> shard(const std::vector<size_t>& order) const {
        if (!group || order.empty()) return order;
        const size_t world = group->size(), count = (order.size()+world-1)/world;
        std::vector<size_t> local;
        local.reserve(count);
        for (size_t i=0;i<count;++i) local.push_back(order[(index+i*world)%order.size()]);
        return local;
    }
    bool any(bool value) const {
        if (!group) return value;
        auto t = torch::zeros({1});
        t.mutable_grad() = torch::tensor({value ? 1.f : 0.f});
        group->exchange(index,{t},true);
        return t.grad().item<float>() != 0;
    }
    double leader_value(double value) const {
        if (!group) return value;
        auto tensor = torch::tensor(value,torch::kDouble);
        group->exchange(index,{tensor},false);
        return tensor.item<double>();
    }
};

template<class Options, class Run>
int run_training_ranks(const Options& options, const TrainingControl& control, Run run) {
    if (options.devices.empty())
        return run(options,control,TrainingRank{nullptr,0,torch::Device(options.cuda ? torch::kCUDA : torch::kCPU)});
    auto devices = rvc::train::parse_training_devices(options.devices);
    if (devices.size()==1) {
        auto local=options;
        local.cuda = devices[0].is_cuda();
        c10::OptionalDeviceGuard active_device;
        if (local.cuda) active_device.reset_device(devices[0]);
        return run(local,control,TrainingRank{nullptr,0,devices[0]});
    }
    rvc::train::detail::ReplicaGroup group(devices.size());
    std::stop_callback cancel(control.stop,[&]{ group.cancel("训练已取消"); });
    const bool all_cuda = std::ranges::all_of(devices,[](auto d){return d.is_cuda();});
    if (!all_cuda && options.amp==AmpMode::On) throw std::invalid_argument("多设备 FP16 训练需要所有 rank 均为 CUDA");
    std::vector<std::exception_ptr> errors(devices.size());
    std::vector<int> statuses(devices.size());
    std::vector<std::jthread> threads;
    try {
        for (size_t i=0;i<devices.size();++i) threads.emplace_back([&,i]{
            try {
                auto local=options;
                local.cuda=devices[i].is_cuda();
                c10::OptionalDeviceGuard active_device;
                if (local.cuda) active_device.reset_device(devices[i]);
                gsv::log::plain("DDP rank {} / {} · {}",i,devices.size(),devices[i].str());
                if (!all_cuda) local.amp=AmpMode::Off;
                auto rank_control=control;
                if(i) rank_control.progress={};
                group.begin_init(i);
                statuses[i]=run(local,rank_control,TrainingRank{&group,i,devices[i]});
                if(statuses[i]) group.cancel("训练 rank "+std::to_string(i)+" 退出");
            } catch(const std::exception& e) {
                errors[i]=std::current_exception();
                group.cancel(e.what());
            } catch(...) {
                errors[i]=std::current_exception();
                group.cancel("训练 rank "+std::to_string(i)+" 失败");
            }
        });
    } catch(...) { group.cancel("无法启动训练 rank"); throw; }
    for(auto& thread:threads) thread.join();
    if(control.stop.stop_requested()) return kTrainingCancelled;
    for(auto& e:errors) if(e) std::rethrow_exception(e);
    for(auto status:statuses) if(status) return status;
    return 0;
}
} // namespace gsv::train
