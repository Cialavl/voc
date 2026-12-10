#pragma once

#include <torch/types.h>

#include <filesystem>
#include <memory>
#include <stop_token>
#include <string_view>

namespace gsv::train {

class FoxJoy {
public:
    FoxJoy(const std::filesystem::path& weights, std::string_view device);
    ~FoxJoy();

    torch::Tensor reverb(const torch::Tensor& stereo, std::stop_token stop) const;

private:
    struct Model;
    std::unique_ptr<Model> model_;
};

} // namespace gsv::train
