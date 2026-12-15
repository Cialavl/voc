import std;
import voc.longcat.profile;
import voc.inference.longcat.assets;

// 资产身份与音色包文件检查的实现单元（模块接口见 longcat_assets.ixx）。
// 只用标准库：服务核心与轻量检查目标都链接本单元，不引入 Torch / foundation。

namespace voc::inference::longcat::assets {
namespace {

namespace fs = std::filesystem;

// UTF-8 → std::filesystem::path（Windows 上 fs::path(std::string) 会按 ANSI 解释，必须显式转换）。
fs::path fs_path(const std::string& utf8) {
    std::u8string text;
    text.reserve(utf8.size());
    for (const char ch : utf8) text.push_back(static_cast<char8_t>(ch));
    return fs::path(std::move(text));
}

std::string to_utf8(const fs::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

bool model_file_extension(const fs::path& path) {
    auto extension = path.extension().u8string();
    std::ranges::transform(extension, extension.begin(),
        [](char8_t ch) { return static_cast<char8_t>(std::tolower(static_cast<unsigned char>(ch))); });
    for (const std::u8string_view allowed : {u8".pt", u8".pth", u8".bin", u8".model", u8".json", u8".txt", u8".blob",
             u8".safetensors", u8".onnx", u8".ckpt", u8".spiece"})
        if (extension == allowed) return true;
    return false;
}

bool inside_dit_package(const fs::path& relative) {
    for (const auto& part : relative) {
        const auto name = part.u8string();
        if (name.rfind(u8"dit_lt", 0) != 0) continue;
        if (name.find(u8"_pkg") == std::u8string::npos) continue;
        if (name.find(u8"cuda") != std::u8string::npos) continue;
        return true;
    }
    return false;
}

std::int64_t nanoseconds(const fs::file_time_type& time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

} // namespace

std::uint64_t fnv1a64(std::span<const std::byte> bytes, std::uint64_t seed) {
    std::uint64_t hash = seed;
    for (const std::byte value : bytes) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<unsigned char>(value));
        hash *= 1099511628211ull;
    }
    return hash;
}

FileStamp stamp_file(const std::string& utf8_path, bool full) {
    FileStamp stamp;
    stamp.path = utf8_path;
    std::error_code ec;
    const auto path = fs_path(utf8_path);
    if (!fs::is_regular_file(path, ec) || ec) return stamp;
    stamp.present = true;
    stamp.size = fs::file_size(path, ec);
    if (ec) {
        stamp.present = false;
        stamp.size = 0;
        return stamp;
    }
    if (const auto modified = fs::last_write_time(path, ec); !ec) stamp.modified_ns = nanoseconds(modified);
    std::ifstream in(path, std::ios::binary);
    if (!in) return stamp;
    std::vector<std::byte> buffer(kSampleBytes);
    if (full || stamp.size <= kFullHashLimit) {
        std::uint64_t hash = 0xcbf29ce484222325ull;
        while (in) {
            in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
            const auto read = in.gcount();
            if (read <= 0) break;
            hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(read)), hash);
        }
        stamp.digest = hash;
        return stamp;
    }
    // 大文件只采样首尾：既避开 13 GB 权重的全量读取，又能识别常见覆盖/替换。
    std::uint64_t hash = 0xcbf29ce484222325ull;
    in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    const auto head = in.gcount();
    if (head > 0)
        hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(head)), hash);
    in.clear();
    in.seekg(-static_cast<std::streamoff>(kSampleBytes), std::ios::end);
    in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    const auto tail = in.gcount();
    if (tail > 0)
        hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(tail)), hash);
    const auto size = static_cast<std::uint64_t>(stamp.size);
    std::array<std::byte, sizeof(size)> size_bytes{};
    for (std::size_t i = 0; i < size_bytes.size(); ++i)
        size_bytes[i] = static_cast<std::byte>((size >> (i * 8)) & 0xFFu);
    stamp.digest = fnv1a64(size_bytes, hash);
    return stamp;
}

AssetStamp stamp_model_assets(const std::string& models_dir) {
    AssetStamp result;
    if (models_dir.empty()) return result;
    const auto root = fs_path(models_dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec) || ec) return result;
    std::vector<std::u8string> relative_paths;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entry_error;
        if (!it->is_regular_file(entry_error) || entry_error) continue;
        const auto relative = it->path().lexically_relative(root);
        const bool related = inside_dit_package(relative) || model_file_extension(relative) ||
                             it->path().filename().u8string().find(u8"weights") != std::u8string::npos;
        if (related) relative_paths.push_back(relative.generic_u8string());
    }
    std::ranges::sort(relative_paths);
    relative_paths.erase(std::unique(relative_paths.begin(), relative_paths.end()), relative_paths.end());
    result.files.reserve(relative_paths.size());
    for (const auto& relative : relative_paths) {
        const std::string relative_utf8(relative.begin(), relative.end());
        FileStamp stamp = stamp_file(to_utf8(root / fs_path(relative_utf8)));
        stamp.path = relative_utf8;
        result.files.push_back(std::move(stamp));
    }
    return result;
}

AssetStamp stamp_voice_assets(const std::string& voice_dir) {
    AssetStamp result;
    if (voice_dir.empty()) return result;
    for (const char* name : {"profile.pt", "source.txt"}) {
        FileStamp stamp = stamp_file(to_utf8(fs_path(voice_dir) / name), true);
        stamp.path = name;
        result.files.push_back(std::move(stamp));
    }
    std::ranges::sort(result.files, {}, &FileStamp::path);
    return result;
}

voc::longcat::profile::VoiceAssetFacts inspect_voice_assets(const std::string& voice_dir) {
    voc::longcat::profile::VoiceAssetFacts facts;
    if (voice_dir.empty()) return facts;
    const auto dir = fs_path(voice_dir);
    std::error_code ec;
    const auto profile = dir / "profile.pt";
    facts.has_profile = fs::is_regular_file(profile, ec) && !ec;
    if (facts.has_profile) {
        const auto size = fs::file_size(profile, ec);
        std::ifstream in(profile, std::ios::binary);
        facts.profile_readable = !ec && size > 0 && static_cast<bool>(in);
    }
    const auto source = dir / "source.txt";
    facts.has_source_text = fs::is_regular_file(source, ec) && !ec;
    if (facts.has_source_text) {
        std::ifstream in(source, std::ios::binary);
        if (in) {
            // 参考台词很小；设 1 MiB 上限，避免异常文件把扫描拖成大分配。
            std::string text(1024 * 1024, '\0');
            in.read(text.data(), static_cast<std::streamsize>(text.size()));
            text.resize(static_cast<std::size_t>(in.gcount()));
            const auto is_space = [](unsigned char ch) {
                return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\f' || ch == '\v';
            };
            std::size_t first = 0;
            std::size_t last = text.size();
            while (first < last && is_space(static_cast<unsigned char>(text[first]))) ++first;
            while (last > first && is_space(static_cast<unsigned char>(text[last - 1]))) --last;
            facts.source_text_empty = first == last;
        }
    }
    facts.has_preview_audio = fs::is_regular_file(dir / "source.wav", ec) && !ec;
    return facts;
}

} // namespace voc::inference::longcat::assets
