#include <cstdint>
import std;
import voc.inference.service.whisper.asr_cache;
import voc.models.whisper.common.types;

import voc.foundation.paths;
import voc.foundation.text;
import voc.foundation.file_identity;

namespace voc::vocsp {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;
constexpr std::string_view kCacheFormat = "voc.whisper.cache.v5";
constexpr std::uint64_t kSmallFileBytes = 256 * 1024;
constexpr std::uint64_t kSampleBytes = 64 * 1024;

void hash_bytes(std::uint64_t& hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= kFnvPrime;
    }
}

void hash_u64(std::uint64_t& hash, std::uint64_t value) { hash_bytes(hash, &value, sizeof(value)); }

void hash_text(std::uint64_t& hash, std::string_view text) {
    hash_u64(hash, text.size());
    hash_bytes(hash, text.data(), text.size());
}

std::string utf8_path(const std::filesystem::path& path) {
    const auto text = path.generic_u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

// Content samples make an in-place rewrite with forged/restored timestamps
// observable without hashing multi-gigabyte weights on every cache lookup.
// Small files (tokenizer/config/JSON) are hashed completely; large weights use
// the head, tail and four evenly spaced interior blocks.
bool hash_file_samples(const std::filesystem::path& file, std::uint64_t bytes, std::uint64_t& hash) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return false;
    std::array<char, kSampleBytes> buffer{};
    const auto read_block = [&](std::uint64_t offset, std::size_t count) {
        input.clear();
        input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!input) return false;
        input.read(buffer.data(), static_cast<std::streamsize>(count));
        if (static_cast<std::size_t>(input.gcount()) != count) return false;
        hash_bytes(hash, buffer.data(), count);
        return true;
    };
    if (bytes <= kSmallFileBytes) return read_block(0, static_cast<std::size_t>(bytes));
    if (!read_block(0, kSampleBytes)) return false;
    if (!read_block(bytes - kSampleBytes, kSampleBytes)) return false;
    constexpr std::size_t kInteriorSamples = 4;
    constexpr std::uint64_t kInteriorBytes = 16 * 1024;
    for (std::size_t i = 1; i <= kInteriorSamples; ++i) {
        const std::uint64_t offset = (bytes / (kInteriorSamples + 1)) * i;
        if (!read_block(offset, kInteriorBytes)) return false;
    }
    return true;
}

// A model is either one regular file (GGML) or a directory (CTranslate2).
// The directory fingerprint covers every regular file with its canonical
// relative path, OS file identity (volume, file id, size, mtime) and content
// samples. Incomplete enumeration (including permission errors or links that
// could redirect the tree) disables the cache instead of producing a partial key.
bool hash_model(const std::filesystem::path& path, std::uint64_t& hash) {
    namespace fs = std::filesystem;
    std::error_code error;
    if (!fs::is_regular_file(path, error) && !fs::is_directory(path, error)) return false;
    std::vector<fs::path> files;
    if (fs::is_regular_file(path, error)) {
        files.push_back(path);
    } else {
        for (fs::recursive_directory_iterator it(path, fs::directory_options::none, error), end;
             !error && it != end; it.increment(error)) {
            if (it->is_symlink(error)) return false;
            if (error) return false;
            if (it->is_directory(error)) {
                if (error) return false;
                continue;
            }
            if (!it->is_regular_file(error) || error) return false;
            files.push_back(it->path());
        }
        if (error || files.empty()) return false;
        std::ranges::sort(files, {}, [&](const fs::path& file) { return utf8_path(file.lexically_relative(path)); });
    }
    for (const auto& file : files) {
        const auto identity = voc::file_identity(utf8_path(file));
        if (identity.volume == 0 || identity.id == 0) return false;
        hash_text(hash, file == path ? std::string("file") : utf8_path(file.lexically_relative(path)));
        hash_u64(hash, identity.volume);
        hash_u64(hash, identity.id);
        hash_u64(hash, identity.bytes);
        hash_u64(hash, identity.modified);
        if (!hash_file_samples(file, identity.bytes, hash)) return false;
    }
    return true;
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
    if (error) return {};

    std::uint64_t hash = kFnvOffset;
    hash_text(hash, kCacheFormat);
    hash_bytes(hash, mono_16k.data(), mono_16k.size() * sizeof(float));
    hash_text(hash, utf8_path(model));
    if (!hash_model(model, hash)) return {};
    hash_text(hash, language);
    hash_text(hash, backend);
    hash_u64(hash, mono_16k.size());
    hash_u64(hash, whisper::sample_rate);
    hash_u64(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(options.beam_size)));
    hash_u64(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(options.num_threads)));
    hash_u64(hash, options.token_timestamps ? 1 : 0);
    hash_u64(hash, options.defer_chinese_decode ? 1 : 0);
    return std::format("v5-{:016x}", hash);
}

bool load_asr_cache(const std::string& cache_dir, const std::string& key, whisper::AsrResult& out) {
    if (key.empty()) return false;
    std::ifstream f(voc::to_path(cache_file(cache_dir, key)), std::ios::binary);
    if (!f) return false;

    std::string header;
    if (!std::getline(f, header)) return false;
    const std::string body(std::istreambuf_iterator<char>{f}, {});
    if (f.bad() || header != std::format("{} {:016x}", key, [&] {
            std::uint64_t hash = kFnvOffset;
            hash_bytes(hash, body.data(), body.size());
            return hash;
        }())) return false;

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
    if (key.empty() || result.tokens.empty() || !voc::ensure_directory(cache_dir)) return false;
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
    std::uint64_t hash = kFnvOffset;
    hash_bytes(hash, body.data(), body.size());
    f << std::format("{} {:016x}\n", key, hash) << body;
    f.close();
    return static_cast<bool>(f);
}

} // namespace voc::vocsp
