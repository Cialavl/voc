#include <torch/types.h>
#include <torch/torch.h>

#include "../../../../../inference/backends/torch/training/parallel.h"

import std;
import rvc.training.api;
import rvc.testing;

int main() try {
    using rvc::train::detail::BucketSampler;
    using voc::torch_backend::ReplicaGroup;
    const std::vector<int64_t> lengths{100,101,140,190,200,201,900,901};
    BucketSampler sampler(lengths,2,2);
    auto left = sampler.order(0,12), right = sampler.order(1,12);
    if (sampler.steps()!=3 || left.size()!=6 || right.size()!=6 || left!=sampler.order(0,12))
        throw std::runtime_error("incorrect deterministic rank lengths");
    std::vector<size_t> counts(lengths.size());
    for (size_t i=0; i<left.size(); ++i) {
        if ((lengths[left[i]]-101)/100 != (lengths[right[i]]-101)/100) throw std::runtime_error("bucket mismatch");
        ++counts.at(left[i]); ++counts.at(right[i]);
    }
    if (counts!=std::vector<size_t>{0,1,1,1,1,4,4,0}) throw std::runtime_error("incorrect source padding");
    ReplicaGroup group(2);
    const torch::Device second(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    auto run = [&](size_t rank) {
        auto t=torch::full({2},rank ? -1.f : 15.f, torch::TensorOptions().device(rank ? second : torch::Device(torch::kCPU)));
        t.requires_grad_(true);
        group.exchange(rank,{t},false);
        if (!t.eq(15).all().item<bool>()) throw std::runtime_error("broadcast failed");
        t.mutable_grad() = torch::full_like(t,rank ? 4.f : 2.f);
        group.exchange(rank,{t},true);
        if (!t.grad().eq(3).all().item<bool>()) throw std::runtime_error("average failed");
        if (rank) t.mutable_grad() = torch::Tensor{};
        group.exchange(rank,{t},true);
        if (!t.grad().eq(1.5f).all().item<bool>()) throw std::runtime_error("unused gradient failed");
    };
    auto peer=std::async(std::launch::async,[&]{try{run(1);}catch(...){group.cancel("peer failed");throw;}});
    try {run(0);}catch(...){group.cancel("leader failed");throw;}
    peer.get();
    ReplicaGroup stopped(2);
    auto pending=std::async(std::launch::async,[&]{
        try{stopped.exchange(0,{},true);}catch(const std::runtime_error&){return true;}return false;
    });
    stopped.cancel("rank terminated");
    if(!pending.get()) return 1;
    std::println("PASS bucket boundaries, cyclic padding, uniform batch count, CPU + {} broadcast, averaged gradients, unused parameter and cancellation",second.str());
    return 0;
} catch(const std::exception& e){std::println(stderr,"{}",e.what());return 1;}
