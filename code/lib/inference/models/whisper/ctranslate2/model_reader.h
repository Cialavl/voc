#pragma once

#include <ctranslate2/models/model_reader.h>

#include <filesystem>
#include <fstream>

namespace voc::whisper::ct2 {

struct ModelReader final : ctranslate2::models::ModelReader {
    explicit ModelReader(std::filesystem::path folder) : folder(std::move(folder)) {}

    std::string get_model_id() const override {
        const auto utf8 = folder.u8string();
        return {utf8.begin(), utf8.end()};
    }

    std::unique_ptr<std::istream> get_file(const std::string& name, bool binary) override {
        auto input = std::make_unique<std::ifstream>(folder / name,
            std::ios::in | (binary ? std::ios::binary : std::ios::openmode{}));
        if (!*input) return nullptr;
        return input;
    }

    std::filesystem::path folder;
};

} // namespace voc::whisper::ct2
