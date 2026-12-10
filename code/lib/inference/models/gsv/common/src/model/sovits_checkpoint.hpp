#pragma once

#include <torch/script.h>

#include <filesystem>
#include <memory>
#include <string_view>

namespace rvc::io { class Value; }

namespace gsv::model {

class SovitsCheckpoint {
public:
    explicit SovitsCheckpoint(const std::filesystem::path& path,
                              const std::filesystem::path& base = {}, std::string_view version = {});
    void apply(torch::jit::Module& graph) const;
    const rvc::io::Value& config() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}
