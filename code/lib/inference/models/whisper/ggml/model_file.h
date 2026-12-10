#pragma once

#include <whisper.h>

#include <filesystem>
#include <fstream>

namespace voc::whisper::ggml {

inline whisper_context* load_model_file(const std::filesystem::path& path, whisper_context_params params) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return nullptr;
    whisper_model_loader loader{
        &file,
        [](void* context, void* output, std::size_t size) {
            auto& input = *static_cast<std::ifstream*>(context);
            input.read(static_cast<char*>(output), static_cast<std::streamsize>(size));
            return static_cast<std::size_t>(input.gcount());
        },
        [](void* context) { return !*static_cast<std::ifstream*>(context); },
        [](void*) {},
    };
    return whisper_init_with_params(&loader, params);
}

} // namespace voc::whisper::ggml
