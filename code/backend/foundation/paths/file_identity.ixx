export module voc.foundation.file_identity;
import std;

export namespace voc {
// A snapshot taken before loading. Empty paths denote unused optional files.
struct FileIdentity {
    std::filesystem::path path;
    std::uint64_t volume{}, id{}, bytes{}, modified{};
    bool operator==(const FileIdentity&) const = default;
};

FileIdentity file_identity(const std::string& path);
std::vector<FileIdentity> model_files(const std::string& path);
}
