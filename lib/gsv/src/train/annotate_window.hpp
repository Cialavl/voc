#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace gsv::train {

struct AnnotationWindowModel {
    std::function<std::size_t()> size;
    std::function<std::filesystem::path(std::size_t)> audio;
    std::function<std::filesystem::path(std::size_t)> playback_audio;
    std::function<std::string(std::size_t)> text;
    std::function<void(std::size_t, std::string)> set_text;
    std::function<void(const std::vector<std::size_t>&)> erase;
    std::function<void(std::size_t, double)> split;
    std::function<void(const std::vector<std::size_t>&, double)> merge;
    std::function<void()> save;
    std::function<bool()> unsaved;
};

void show_annotation_window(AnnotationWindowModel model, std::size_t start, std::size_t page_size,
                            void* owner_window);

}  // namespace gsv::train
