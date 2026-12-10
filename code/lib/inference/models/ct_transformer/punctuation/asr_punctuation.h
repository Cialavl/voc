#pragma once

#include <filesystem>
#include <memory>
#include <string>

namespace voc::vocsp {

class AsrPunctuation {
public:
    explicit AsrPunctuation(const std::filesystem::path& model);
    ~AsrPunctuation();

    std::string restore(const std::string& text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool punctuation_runtime_available();

} // namespace voc::vocsp
