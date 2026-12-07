#pragma once
#include "model/hubert_protocol.hpp"
#include <filesystem>
#include <memory>

namespace gsv::model {
class NativeCudaPipe {
  public:
    static std::filesystem::path executable(const wchar_t *name);
    NativeCudaPipe(const std::filesystem::path &exe, const std::filesystem::path &model, int index, bool half,
                   const std::filesystem::path &additional_model = {});
    ~NativeCudaPipe();
    void send(const void *bytes, size_t count);
    void receive(void *bytes, size_t count);
    hubert_wire::Response header();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace gsv::model
