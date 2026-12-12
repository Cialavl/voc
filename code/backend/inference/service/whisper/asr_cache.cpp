#include <cstdint>
import std;
import voc.inference.service.whisper.asr_cache;
import voc.models.whisper.common.types;

import voc.foundation.paths;
import voc.foundation.text;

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
    return std::format("v3-{:016x}", hash);
}

bool load_asr_cache(const std::string& cache_dir, const std::string& key, whisper::AsrResult& out) {
    std::ifstream f(voc::to_path(cache_file(cache_dir, key)), std::ios::binary);
    if (!f) return false;

    std::string header;
    if (!std::getline(f, header)) return false;
    const std::string body(std::istreambuf_iterator<char>{f}, {});
    if (f.bad() || header != std::format("{} {:016x}", key, fnv1a(body.data(), body.size()))) return false;

    std::istringstream input(body);
    input.imbue(std::locale::classic());
    whisper::AsrResult result;
    std::size_t count{};
    if (!(input >> result.seconds >> count >> std::quoted(result.language) >> std::quoted(result.text)) ||
        !std::isfinite(result.seconds) || result.seconds < 0 || count == 0 || count > body.size()) return false;
    for (std::size_t i = 0; i < count; ++i) {
        whisper::AsrToken token;
        if (!(input >> token.start >> token.end >> std::quoted(token.text)) ||
            !std::isfinite(token.start) || !std::isfinite(token.end) || token.start < 0 || token.end < token.start)
            return false;
        result.tokens.push_back(std::move(token));
    }
    if (!(input >> std::ws).eof()) return false;
    out = std::move(result);
    return true;
}

bool save_asr_cache(const std::string& cache_dir, const std::string& key, const whisper::AsrResult& result) {
    if (result.tokens.empty() || !voc::ensure_directory(cache_dir)) return false;
    // 完整保留浮点时间戳和词内空白，缓存命中与首次识别给对齐器相同的输入。
    std::ostringstream payload;
    payload.imbue(std::locale::classic());
    payload << std::setprecision(std::numeric_limits<double>::max_digits10)
            << result.seconds << ' ' << result.tokens.size() << ' ' << std::quoted(result.language)
            << ' ' << std::quoted(result.text) << '\n';
    for (const auto& token : result.tokens)
        payload << token.start << ' ' << token.end << ' ' << std::quoted(token.text) << '\n';
    const auto body = payload.view();
    std::ofstream f(voc::to_path(cache_file(cache_dir, key)), std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << std::format("{} {:016x}\n", key, fnv1a(body.data(), body.size())) << body;
    f.close();
    return static_cast<bool>(f);
}

} // namespace voc::vocsp
