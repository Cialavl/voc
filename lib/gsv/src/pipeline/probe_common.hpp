// ============================================================================
// gsv_cpp —— src/pipeline/probe_common.hpp
// probe 目录相关的共用小工具（--probe-verify 与 --probe-pipeline 都要用）
// ============================================================================
#pragma once

#include "model/model_set.hpp"

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>

namespace gsv::pipeline::probe {

inline constexpr std::int64_t kDefaultSeed = 20261121;

inline std::string size_text(const std::filesystem::path& path) {
    const double megabytes = static_cast<double>(gsv::model::ModelFiles::file_size(path)) / (1024.0 * 1024.0);
    return std::format("{:.1f} MB", megabytes);
}

// 从 probe/text.json 里取 "seed": 20261121（不引入 JSON 依赖，按已知导出格式做最小解析）
inline std::optional<std::int64_t> read_seed_from_text_json(const std::filesystem::path& path) {
    std::ifstream stream;
    stream.open(path, std::ios::binary);
    if (!stream) {
        return std::nullopt;
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    const std::string text = buffer.str();
    const std::size_t key = text.find("\"seed\"");
    if (key == std::string::npos) {
        return std::nullopt;
    }
    std::size_t cursor = key + 6;
    while (cursor < text.size() &&
           (text[cursor] == ' ' || text[cursor] == ':' || text[cursor] == '\t' || text[cursor] == '\n' ||
            text[cursor] == '\r')) {
        ++cursor;
    }
    if (cursor >= text.size() || std::isdigit(static_cast<unsigned char>(text[cursor])) == 0) {
        return std::nullopt;
    }
    std::int64_t value = 0;
    while (cursor < text.size() && std::isdigit(static_cast<unsigned char>(text[cursor])) != 0) {
        value = value * 10 + (text[cursor] - '0');
        ++cursor;
    }
    return value;
}

// probe 目录解析：显式给出优先，否则 <models>/probe
inline std::filesystem::path resolve_probe_dir(const std::filesystem::path& models_dir,
                                               const std::filesystem::path& explicit_probe_dir) {
    if (!explicit_probe_dir.empty()) {
        return explicit_probe_dir;
    }
    return models_dir / "probe";
}

}  // namespace gsv::pipeline::probe
