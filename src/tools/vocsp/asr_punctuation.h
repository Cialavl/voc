#pragma once

#include <filesystem>
#include <memory>
#include <stop_token>
#include <string>

namespace voc::vocsp {

class AsrPunctuation {
public:
    explicit AsrPunctuation(const std::filesystem::path& model);
    ~AsrPunctuation();

    std::string restore(const std::string& text) const;
    static bool prepare(const std::filesystem::path& directory, std::stop_token stop);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp
