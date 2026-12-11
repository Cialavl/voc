module;

#include <cstring>

module gsv.frontend;
import std;
import gsv.frontend.data;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::frontend::data {
namespace {

#pragma pack(push, 1)
struct Header {
    char magic[4];
    std::uint16_t version;
    std::uint16_t header_size;
    std::uint32_t kind;
    std::uint32_t n_sections;
    std::uint32_t name_size;
    std::uint32_t reserved;
    std::uint64_t reserved2;
};
struct SectionEntry {
    char name[32];
    std::uint64_t offset;
    std::uint64_t size;
};
#pragma pack(pop)

static_assert(sizeof(Header) == 32, "GSVF header 必须是 32 字节");
static_assert(sizeof(SectionEntry) == 48, "GSVF section 必须是 48 字节");

Error make_error(std::string code, std::string message) { return Error{std::move(code), std::move(message), {}}; }

// C++20 的 path::u8string() 返回 std::u8string(char8_t)，错误信息里换成 char 字符串。
std::string path_text(const std::filesystem::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

}  // namespace

std::optional<Error> GsvfFile::open(const std::filesystem::path& path, GsvfFile* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return make_error("frontend_data", "cannot open " + path_text(path));
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < static_cast<std::streamoff>(sizeof(Header))) {
        return make_error("frontend_data", "file too small: " + path_text(path));
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return make_error("frontend_data", "read failed: " + path_text(path));
    }

    Header header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (std::memcmp(header.magic, "GSVF", 4) != 0) {
        return make_error("frontend_data", "bad magic: " + path_text(path));
    }
    if (header.version != 1 || header.header_size < sizeof(Header)) {
        return make_error("frontend_data", "unsupported version: " + path_text(path));
    }
    const std::size_t dir_bytes = static_cast<std::size_t>(header.n_sections) * sizeof(SectionEntry);
    if (sizeof(Header) + dir_bytes > bytes.size()) {
        return make_error("frontend_data", "truncated section table: " + path_text(path));
    }

    out->bytes_ = std::move(bytes);
    out->kind_ = header.kind;
    out->sections_.clear();
    for (std::uint32_t i = 0; i < header.n_sections; ++i) {
        SectionEntry entry{};
        std::memcpy(&entry, out->bytes_.data() + sizeof(Header) + i * sizeof(SectionEntry), sizeof(entry));
        if (entry.offset > out->bytes_.size() || entry.size > out->bytes_.size() - entry.offset) {
            return make_error("frontend_data", "section out of range: " + path_text(path));
        }
        std::size_t name_len = 0;
        while (name_len < sizeof(entry.name) && entry.name[name_len] != '\0') {
            ++name_len;
        }
        out->sections_.emplace(std::string(entry.name, name_len), std::pair{entry.offset, entry.size});
    }
    return std::nullopt;
}

std::span<const std::uint8_t> GsvfFile::section(std::string_view name) const noexcept {
    const auto it = sections_.find(std::string(name));
    if (it == sections_.end()) {
        return {};
    }
    return std::span<const std::uint8_t>(bytes_.data() + it->second.first, static_cast<std::size_t>(it->second.second));
}

std::vector<std::string_view> GsvfFile::string_pool(std::string_view base_name) const {
    const auto off_bytes = section(std::string(base_name) + ".off");
    const auto txt_bytes = section(std::string(base_name) + ".txt");
    if (off_bytes.empty()) {
        return {};
    }
    const std::size_t count = off_bytes.size() / sizeof(std::uint32_t);
    if (count < 1) {
        return {};
    }
    const auto* offsets = reinterpret_cast<const std::uint32_t*>(off_bytes.data());
    std::vector<std::string_view> out;
    out.reserve(count - 1);
    const char* text = reinterpret_cast<const char*>(txt_bytes.data());
    const std::size_t text_size = txt_bytes.size();
    for (std::size_t i = 0; i + 1 < count; ++i) {
        const std::size_t begin = offsets[i];
        const std::size_t end = offsets[i + 1];
        if (begin > text_size || end > text_size || begin > end) {
            out.emplace_back();
            continue;
        }
        out.emplace_back(text + begin, end - begin);
    }
    return out;
}

std::uint32_t GsvfFile::u32(std::span<const std::uint8_t> s, std::size_t index) const noexcept {
    if ((index + 1) * sizeof(std::uint32_t) > s.size()) {
        return 0;
    }
    std::uint32_t v = 0;
    std::memcpy(&v, s.data() + index * sizeof(std::uint32_t), sizeof(v));
    return v;
}

std::int32_t GsvfFile::i32(std::span<const std::uint8_t> s, std::size_t index) const noexcept {
    return static_cast<std::int32_t>(u32(s, index));
}

float GsvfFile::f32(std::span<const std::uint8_t> s, std::size_t index) const noexcept {
    if ((index + 1) * sizeof(float) > s.size()) {
        return 0.0F;
    }
    float v = 0.0F;
    std::memcpy(&v, s.data() + index * sizeof(float), sizeof(v));
    return v;
}

std::span<const std::uint32_t> GsvfFile::u32_span(std::span<const std::uint8_t> s) const noexcept {
    return std::span<const std::uint32_t>(reinterpret_cast<const std::uint32_t*>(s.data()), s.size() / sizeof(std::uint32_t));
}

std::span<const float> GsvfFile::f32_span(std::span<const std::uint8_t> s) const noexcept {
    return std::span<const float>(reinterpret_cast<const float*>(s.data()), s.size() / sizeof(float));
}

std::optional<Error> FrontendData::open(const std::filesystem::path& data_dir, FrontendData* out) {
    std::error_code ec;
    if (!std::filesystem::is_directory(data_dir, ec)) {
        return make_error("frontend_data", "data_dir not found: " + path_text(data_dir));
    }
    const auto manifest = data_dir / "manifest.json";
    if (!std::filesystem::exists(manifest, ec)) {
        return make_error("frontend_data", "manifest.json missing in " + path_text(data_dir));
    }
    out->dir_ = data_dir;
    out->cache_.clear();
    return std::nullopt;
}

const GsvfFile* FrontendData::file(std::string_view relative_path) {
    const std::string key(relative_path);
    const auto it = cache_.find(key);
    if (it != cache_.end()) {
        return &it->second;
    }
    GsvfFile loaded;
    if (GsvfFile::open(dir_ / std::filesystem::path(std::string(relative_path)), &loaded)) {
        return nullptr;
    }
    const auto [pos, ok] = cache_.emplace(key, std::move(loaded));
    return ok ? &pos->second : nullptr;
}

}  // namespace gsv::frontend::data
} // extern "C++"
