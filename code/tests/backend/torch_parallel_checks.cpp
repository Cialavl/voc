#include "backend/inference/backends/torch/training/parallel.h"
import std;
import voc.compute.runtime;

namespace {
using voc::torch_backend::ReplicaGroup;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_devices() {
    voc::compute::validate_devices("cpu");
    for (auto invalid : {"", "cpu,cpu", "cpu,", "unknown"}) {
        try {
            voc::compute::validate_devices(invalid);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("invalid training device accepted");
    }
}

void check_exchange() {
    ReplicaGroup group(2);
    auto run = [&](std::size_t rank) {
        auto tensor = torch::full({2}, rank == 0 ? 4.f : 0.f, torch::kFloat);
        group.exchange(rank, {tensor}, false);
        check(tensor.eq(4.f).all().item<bool>(), "parameter broadcast failed");
        tensor.mutable_grad() = torch::full_like(tensor, rank == 0 ? 2.f : 6.f);
        group.exchange(rank, {tensor}, true);
        check(tensor.grad().eq(4.f).all().item<bool>(), "gradient reduction failed");
        if (rank == 1) tensor.mutable_grad() = torch::Tensor{};
        group.exchange(rank, {tensor}, true);
        check(tensor.grad().eq(2.f).all().item<bool>(), "missing gradient reduction failed");
    };
    auto peer = std::async(std::launch::async, [&] {
        try { run(1); } catch (...) { group.cancel("peer failed"); throw; }
    });
    try { run(0); } catch (...) { group.cancel("leader failed"); throw; }
    peer.get();
}

void check_failure() {
    ReplicaGroup group(2);
    auto run = [&](std::size_t rank) {
        try {
            group.exchange(rank, {}, rank == 0);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string{};
    };
    auto peer = std::async(std::launch::async, [&] { return run(1); });
    const auto failure = run(0);
    check(!failure.empty() && peer.get() == failure, "collective failure did not reach both ranks");
}
}

int main() try {
    check_devices();
    check_exchange();
    check_failure();
    std::println("PASS CPU devices, parameter broadcast, gradient reduction and collective failure");
    return 0;
} catch (const std::exception& error) {
    std::println(stderr, "{}", error.what());
    return 1;
}
