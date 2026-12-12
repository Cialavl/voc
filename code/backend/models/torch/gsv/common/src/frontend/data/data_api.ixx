export module gsv.frontend.data;
import std;
export import gsv.frontend.frontend_types;

export extern "C++" {

// ============================================================================
// src/frontend/data/gsvf.hpp —— 前端二进制容器 (GSVF) 读取器
//
// 格式定义见 out/models/frontend/README.md §1（m2-data 导出）：
//   小端；32B header + 48B section 目录 + 8B 对齐 payload。
//   字符串池 = <name>.off (u32[count+1] 字节偏移) + <name>.txt (UTF-8 拼接)。
// 设计：整个文件读入内存（核心数据 55MB，最大 wordsegment 12MB），
//       提供按 section 名取只读 span + 小端类型化读取 + 字符串池视图。
// ============================================================================

namespace gsv::frontend::data {

class GsvfFile {
public:
    GsvfFile() = default;
    GsvfFile(const GsvfFile&) = delete;
    GsvfFile& operator=(const GsvfFile&) = delete;
    GsvfFile(GsvfFile&&) = default;
    GsvfFile& operator=(GsvfFile&&) = default;

    // 打开并校验；失败返回 Error{code="frontend_data", message=...}
    static std::optional<Error> open(const std::filesystem::path& path, GsvfFile* out);

    std::uint32_t kind() const noexcept { return kind_; }
    std::size_t section_count() const noexcept { return sections_.size(); }

    // 按 section 名取只读字节视图；不存在返回空 span
    std::span<const std::uint8_t> section(std::string_view name) const noexcept;

    // 容器内字符串池：off = u32[count+1]，txt = UTF-8 拼接；返回所有字符串视图
    std::vector<std::string_view> string_pool(std::string_view base_name) const;

    // 小端类型化读取（越界返回 0 / 空）
    std::uint32_t u32(std::span<const std::uint8_t> s, std::size_t index) const noexcept;
    std::int32_t i32(std::span<const std::uint8_t> s, std::size_t index) const noexcept;
    float f32(std::span<const std::uint8_t> s, std::size_t index) const noexcept;
    std::span<const std::uint32_t> u32_span(std::span<const std::uint8_t> s) const noexcept;
    std::span<const float> f32_span(std::span<const std::uint8_t> s) const noexcept;

    const std::uint8_t* data() const noexcept { return bytes_.data(); }
    std::size_t size() const noexcept { return bytes_.size(); }

private:
    std::vector<std::uint8_t> bytes_;
    std::unordered_map<std::string, std::pair<std::uint64_t, std::uint64_t>> sections_;
    std::uint32_t kind_ = 0;
};

// 前端数据目录：out/models/frontend/ 下的多文件缓存
class FrontendData {
public:
    static std::optional<Error> open(const std::filesystem::path& data_dir, FrontendData* out);
    const std::filesystem::path& dir() const noexcept { return dir_; }

    // 相对路径（如 "pypinyin.bin"、"jieba/dict.bin"）；按需加载并缓存
    const GsvfFile* file(std::string_view relative_path);

private:
    std::filesystem::path dir_;
    std::unordered_map<std::string, GsvfFile> cache_;
};

}  // namespace gsv::frontend::data

// ============================================================================
// src/frontend/data/frontend_data.hpp —— 聚合头（gsvf + FrontendData）
// ============================================================================

}
