#include "lib/workflows/assets/models/asr_download.h"

#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>

#include <array>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <system_error>

namespace voc::vocsp {
namespace {

namespace fs = std::filesystem;

template <class Close>
using Handle = std::unique_ptr<void, Close>;

[[noreturn]] void win_error(const char* context) {
    throw std::system_error(GetLastError(), std::system_category(), context);
}

void hash_check(NTSTATUS status) {
    if (status < 0) throw std::runtime_error("无法计算 ASR 模型 SHA-256");
}

bool verify(const fs::path& file, std::string_view expected, std::stop_token stop) {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    hash_check(BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0));
    const auto close_algorithm = [](BCRYPT_ALG_HANDLE value) { BCryptCloseAlgorithmProvider(value, 0); };
    const auto algorithm_guard = Handle<decltype(close_algorithm)>(algorithm, close_algorithm);
    BCRYPT_HASH_HANDLE hash = nullptr;
    hash_check(BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0));
    const auto hash_guard = Handle<decltype(&BCryptDestroyHash)>(hash, BCryptDestroyHash);
    std::ifstream input(file, std::ios::binary);
    std::array<unsigned char, 65536> buffer{};
    while (!stop.stop_requested() && input) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        if (input.gcount()) hash_check(BCryptHashData(hash, buffer.data(), static_cast<ULONG>(input.gcount()), 0));
    }
    if (stop.stop_requested()) return false;
    if (input.bad() || !input.eof()) throw std::runtime_error("无法读取下载的 ASR 模型");
    std::array<unsigned char, 32> digest{};
    hash_check(BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0));
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    actual.reserve(64);
    for (unsigned char byte : digest) {
        actual += hex[byte >> 4];
        actual += hex[byte & 15];
    }
    return actual == expected;
}

// Returns the number of committed bytes even when a mirror ends a response early.
std::uint64_t transfer(const wchar_t* url, std::optional<std::uint64_t> bytes, const fs::path& file,
                       std::uint64_t received, std::stop_token stop, bool allow_http = false) {
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof(parts);
    parts.dwHostNameLength = parts.dwUrlPathLength = parts.dwExtraInfoLength = DWORD(-1);
    if (!WinHttpCrackUrl(url, 0, 0, &parts) || (parts.nScheme != INTERNET_SCHEME_HTTPS &&
            !(allow_http && parts.nScheme == INTERNET_SCHEME_HTTP))) {
        throw std::invalid_argument("ASR 模型下载地址无效");
    }
    const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
    std::wstring path(parts.lpszUrlPath, parts.dwUrlPathLength);
    if (parts.dwExtraInfoLength) path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
    const auto close = WinHttpCloseHandle;
    const auto session = Handle<decltype(close)>(WinHttpOpen(L"voc-native-asr/1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0), close);
    if (!session || !WinHttpSetTimeouts(session.get(), 5000, 10000, 10000, 15000)) win_error("初始化 ASR 下载");
    const auto connection = Handle<decltype(close)>(WinHttpConnect(session.get(), host.c_str(), parts.nPort, 0), close);
    if (!connection) win_error("连接 ASR 下载源");
    const auto request = Handle<decltype(close)>(WinHttpOpenRequest(connection.get(), L"GET", path.c_str(), nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
        parts.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0), close);
    if (!request) win_error("创建 ASR 下载请求");
    const auto range = received ? L"Range: bytes=" + std::to_wstring(received) + L"-" : std::wstring{};
    if (!WinHttpSendRequest(request.get(), range.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : range.c_str(),
        static_cast<DWORD>(range.size()), WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(request.get(), nullptr)) {
        win_error("接收 ASR 模型");
    }
    DWORD status = 0, count = sizeof(status);
    if (!WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX, &status, &count, WINHTTP_NO_HEADER_INDEX)) win_error("读取 ASR 下载状态");
    if (received && status == 200) received = 0; // Server ignored Range and sent the complete resource.
    if (received) {
        std::array<wchar_t, 160> header{};
        DWORD header_bytes = sizeof(header);
        if (status != 206 || !WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_CONTENT_RANGE,
            WINHTTP_HEADER_NAME_BY_INDEX, header.data(), &header_bytes, WINHTTP_NO_HEADER_INDEX)) {
            throw std::runtime_error("ASR 下载源未确认断点，部分文件已保留");
        }
        const std::wstring_view response(header.data());
        if (!response.starts_with(L"bytes " + std::to_wstring(received) + L"-") ||
            (bytes && !response.ends_with(L"/" + std::to_wstring(*bytes)))) {
            throw std::runtime_error("ASR 下载源返回的字节范围不匹配");
        }
    } else if (status != 200) {
        throw std::runtime_error("ASR 下载 HTTP " + std::to_string(status));
    }
    std::ofstream output(file, std::ios::binary | (received ? std::ios::app : std::ios::trunc));
    if (!output) throw std::runtime_error("无法写入 ASR 模型缓存");
    std::array<char, 65536> data{};
    while (!stop.stop_requested()) {
        DWORD chunk = 0;
        if (!WinHttpReadData(request.get(), data.data(), static_cast<DWORD>(data.size()), &chunk)) win_error("读取 ASR 模型数据");
        if (!chunk) break;
        received += chunk;
        if (bytes && received > *bytes) throw std::runtime_error("模型大小超出清单");
        output.write(data.data(), chunk);
        if (!output) throw std::runtime_error("写入 ASR 模型数据失败");
    }
    output.close();
    if (!output) throw std::runtime_error("写入 ASR 模型缓存失败");
    return received;
}

} // namespace

bool ensure_asr_asset(const fs::path& directory, const AsrAsset& asset, std::stop_token stop, bool verify_cached) {
    const auto target = directory / asset.filename;
    const auto check_cached = [&] {
        if (!verify_cached) return true;
        if (fs::file_size(target) != asset.bytes || (!asset.sha256.empty() && !verify(target, asset.sha256, stop))) {
            if (stop.stop_requested()) return false;
            throw std::invalid_argument("现有 ASR 模型文件与预设的大小或 SHA-256 不匹配");
        }
        return !stop.stop_requested();
    };
    if (fs::is_regular_file(target)) return check_cached();
    fs::create_directories(directory);
    auto lock_path = target;
    lock_path += L".download.lock";
    const auto lock = CreateFileW(lock_path.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (lock == INVALID_HANDLE_VALUE) win_error("锁定 ASR 模型缓存");
    const auto lock_guard = Handle<decltype(&CloseHandle)>(lock, CloseHandle);
    if (fs::is_regular_file(target)) return check_cached();
    auto partial = target;
    partial += L".part";
    auto received = fs::is_regular_file(partial) ? fs::file_size(partial) : std::uint64_t{0};
    if (received > asset.bytes) received = 0;
    for (int attempt = 0; received != asset.bytes && attempt < 3 && !stop.stop_requested(); ++attempt) {
        const auto next = transfer(asset.url, asset.bytes, partial, received, stop);
        if (next <= received) break;
        received = next;
    }
    if (stop.stop_requested()) return false;
    if (received != asset.bytes) throw std::runtime_error("ASR 模型下载中断，已保留续传进度");
    if (!asset.sha256.empty() && !verify(partial, asset.sha256, stop)) {
        if (stop.stop_requested()) return false;
        fs::remove(partial);
        throw std::runtime_error("ASR 模型 SHA-256 校验失败");
    }
    if (stop.stop_requested()) return false;
    if (!MoveFileExW(partial.c_str(), target.c_str(), MOVEFILE_WRITE_THROUGH)) win_error("发布 ASR 模型");
    return true;
}

bool download_model_file(const fs::path& target, const std::wstring& url,
                         std::optional<std::uint64_t> size, std::string_view sha256, bool force) {
    fs::create_directories(target.parent_path());
    auto lock_path = target;
    lock_path += L".download.lock";
    const auto handle = CreateFileW(lock_path.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (handle == INVALID_HANDLE_VALUE) win_error("锁定模型缓存");
    const auto guard = Handle<decltype(&CloseHandle)>(handle, CloseHandle);
    const auto valid = [&](const fs::path& path) {
        return fs::is_regular_file(path) && (!size || fs::file_size(path) == *size) &&
               (sha256.empty() || verify(path, sha256, {}));
    };
    if (!force && valid(target)) return false;
    auto partial = target;
    partial += L".part";
    for (int attempt = 0; ; ++attempt) {
        try {
            // An unverified/custom resource may have changed between requests.
            // Resume across invocations only with a known digest and size.
            auto received = size && !sha256.empty() && fs::is_regular_file(partial) ? fs::file_size(partial) : 0;
            if (received >= size.value_or(UINT64_MAX) && !valid(partial)) received = 0;
            if (!size || received != *size || !fs::exists(partial))
                transfer(url.c_str(), size, partial, received, {}, true);
            if (size && fs::file_size(partial) < *size) throw std::runtime_error("下载中断");
            if (!valid(partial)) {
                fs::remove(partial);
                throw std::runtime_error("模型大小或 SHA-256 校验失败");
            }
            if (!MoveFileExW(partial.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                win_error("发布模型文件");
            return true;
        } catch (const std::exception&) {
            if (attempt == 2) throw;
        }
    }
}

} // namespace voc::vocsp
