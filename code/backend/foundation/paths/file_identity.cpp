module;
#include <windows.h>

module voc.foundation.file_identity;
import std;
import voc.foundation.paths;

namespace voc {
namespace {
FileIdentity snapshot(const std::filesystem::path& path) {
    std::error_code error;
    auto canonical = std::filesystem::canonical(path, error);
    if (error) return {path};
    const auto handle = CreateFileW(canonical.c_str(), FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return {path};
    BY_HANDLE_FILE_INFORMATION info{};
    const bool ok = GetFileInformationByHandle(handle, &info);
    CloseHandle(handle);
    if (!ok) return {path};
    const auto combine = [](DWORD high, DWORD low) { return (std::uint64_t(high) << 32) | low; };
    return {std::move(canonical), info.dwVolumeSerialNumber, combine(info.nFileIndexHigh, info.nFileIndexLow),
            combine(info.nFileSizeHigh, info.nFileSizeLow),
            combine(info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime)};
}
}

FileIdentity file_identity(const std::string& path) {
    return path.empty() ? FileIdentity{} : snapshot(to_path(path));
}

std::vector<FileIdentity> model_files(const std::string& path) {
    namespace fs = std::filesystem;
    if (path.empty()) return {};
    if (!is_directory(path)) return {file_identity(path)};
    // In-place edits do not update directory timestamps. Snapshot individual
    // weights and model descriptions, ignoring generated audio and log files.
    std::vector<FileIdentity> result;
    std::error_code ec;
    for (fs::directory_iterator it(to_path(path), ec), end; !ec && it != end; it.increment(ec)) {
        const auto& file = it->path();
        const auto ext = file.extension();
        if (ext == ".pt" || ext == ".pth" || ext == ".ckpt" || ext == ".json" || ext == ".bin")
            result.push_back(snapshot(file));
    }
    std::ranges::sort(result, {}, &FileIdentity::path);
    return result;
}
}
