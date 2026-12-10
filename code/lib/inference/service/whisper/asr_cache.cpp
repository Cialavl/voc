#include "lib/inference/service/whisper/asr_cache.h"
#include "lib/inference/models/whisper/common/types.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>

namespace voc::vocsp {
namespace {

// FNV-1a 64：够用且不引入哈希依赖
std::uint64_t fnv1a(const void* data, std::size_t size, std::uint64_t seed = 1469598103934665603ull) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint64_t hash = seed;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string cache_file(const std::string& dir, const std::string& key) {
    return voc::path_join(dir, key + ".asr");
}

} // namespace

std::string asr_cache_key(const std::vector<float>& mono_16k, const std::string& model_path,
                          std::string_view language, std::string_view backend,
                          const whisper::WhisperDecodeOptions& options) {
    namespace fs = std::filesystem;
    std::error_code error;
    const auto model = fs::canonical(voc::to_path(model_path), error);
    if (error || !fs::is_regular_file(model, error)) return {};
    const auto bytes = fs::file_size(model, error);
    if (error) return {};
    const auto modified = fs::last_write_time(model, error);
    if (error) return {};

    std::uint64_t hash = fnv1a(mono_16k.data(), mono_16k.size() * sizeof(float));
    const auto model_id = model.generic_u8string();
    hash = fnv1a(model_id.data(), model_id.size(), hash);
    hash = fnv1a(language.data(), language.size(), hash);
    hash = fnv1a(backend.data(), backend.size(), hash);
    const std::uint64_t metadata[] = {mono_16k.size(), model_id.size(), language.size(), backend.size(),
        bytes, static_cast<std::uint64_t>(modified.time_since_epoch().count()), whisper::sample_rate,
        static_cast<std::uint64_t>(options.beam_size), static_cast<std::uint64_t>(options.num_threads),
        options.token_timestamps, options.defer_chinese_decode};
    hash = fnv1a(metadata, sizeof(metadata), hash);
    return std::format("v2-{:016x}", hash);
}

bool load_asr_cache(const std::string& cache_dir, const std::string& key, whisper::AsrResult& out) {
    std::ifstream f(voc::to_path(cache_file(cache_dir, key)), std::ios::binary);
    if (!f) return false;

    whisper::AsrResult result;
    std::string line;
    bool saw_header = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (!saw_header) {
            if (line.rfind("seconds=", 0) != 0) return false;
            result.seconds = std::atof(line.c_str() + 8);
            saw_header = true;
            continue;
        }
        const auto t1 = line.find('\t');
        if (t1 == std::string::npos) return false;
        const auto t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) return false;
        whisper::AsrToken token;
        token.start = std::atof(line.substr(0, t1).c_str()) / 1000.0;
        token.end = std::atof(line.substr(t1 + 1, t2 - t1 - 1).c_str()) / 1000.0;
        token.text = line.substr(t2 + 1);
        result.text += token.text;
        result.tokens.push_back(std::move(token));
    }
    if (!saw_header) return false;
    out = std::move(result);
    return true;
}

bool save_asr_cache(const std::string& cache_dir, const std::string& key, const whisper::AsrResult& result) {
    if (!voc::ensure_directory(cache_dir)) return false;
    std::ofstream f(voc::to_path(cache_file(cache_dir, key)), std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << "seconds=" << result.seconds << '\n';
    for (const auto& token : result.tokens) {
        std::string text = token.text;
        for (char& c : text)
            if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        f << static_cast<long long>(token.start * 1000.0) << '\t'
          << static_cast<long long>(token.end * 1000.0) << '\t' << text << '\n';
    }
    return static_cast<bool>(f);
}

} // namespace voc::vocsp
