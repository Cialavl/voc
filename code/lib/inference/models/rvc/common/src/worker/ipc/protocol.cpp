#include "rvc/worker/protocol.hpp"

#include <boost/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace rvc::worker {
namespace {

template <typename T>
T read_at(const void* base, size_t offset) {
    T value{};
    std::memcpy(&value, static_cast<const unsigned char*>(base) + offset, sizeof(T));
    return value;
}

template <typename T>
void write_at(void* base, size_t offset, T value) {
    std::memcpy(static_cast<unsigned char*>(base) + offset, &value, sizeof(T));
}

#if defined(_WIN32)
std::wstring to_wide(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), length);
    return out;
}
#endif

}  // namespace

std::expected<EngineConfig, std::string> load_engine_config(const std::filesystem::path& path) {
    try {
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            return std::unexpected("cannot open worker config: " + path.string());
        }
        std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
        const auto json = boost::json::parse(text).as_object();
        EngineConfig config;
        if (const auto* value = json.if_contains("device")) config.device = value->as_string().c_str();
        if (const auto* value = json.if_contains("rvc_root")) {
            config.rvc_root = value->as_string().c_str();
        }
        if (const auto* value = json.if_contains("model_path")) {
            config.model_path = value->as_string().c_str();
        }
        if (const auto* value = json.if_contains("index_path")) {
            config.index_path = value->as_string().c_str();
        }
        if (const auto* value = json.if_contains("sample_rate")) {
            config.sample_rate = static_cast<int32_t>(value->to_number<int64_t>());
        }
        if (const auto* value = json.if_contains("block_ms")) {
            config.block_ms = value->to_number<double>();
        }
        if (const auto* value = json.if_contains("crossfade_ms")) {
            config.crossfade_ms = value->to_number<double>();
        }
        if (const auto* value = json.if_contains("extra_ms")) {
            config.extra_ms = value->to_number<double>();
        }
        if (const auto* value = json.if_contains("noise_reference_dir")) {
            config.noise_reference_dir = value->as_string().c_str();
        }
        if (const auto* value = json.if_contains("use_fp16")) {
            config.use_fp16 = value->as_bool();
        }
        if (const auto* value = json.if_contains("use_cuda_graphs")) {
            config.use_cuda_graphs = value->as_bool();
        }
        return config;
    } catch (const std::exception& error) {
        return std::unexpected(std::string{"failed to parse worker config: "} + error.what());
    }
}

struct SharedBlock::Impl {
#if defined(_WIN32)
    HANDLE mapping = nullptr;
#endif
    void* view = nullptr;
    uint32_t bytes = kMapBytes;
};

SharedBlock::SharedBlock(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SharedBlock::SharedBlock(SharedBlock&&) noexcept = default;
SharedBlock& SharedBlock::operator=(SharedBlock&&) noexcept = default;

SharedBlock::~SharedBlock() {
#if defined(_WIN32)
    if (impl_) {
        if (impl_->view != nullptr) {
            UnmapViewOfFile(impl_->view);
        }
        if (impl_->mapping != nullptr) {
            CloseHandle(impl_->mapping);
        }
    }
#endif
}

std::expected<SharedBlock, std::string> SharedBlock::create(std::string_view name) {
#if defined(_WIN32)
    auto impl = std::make_unique<Impl>();
    const std::wstring wide = to_wide(name);
    impl->mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, kMapBytes, wide.c_str());
    if (impl->mapping == nullptr) {
        return std::unexpected("CreateFileMappingW failed: " + std::to_string(GetLastError()));
    }
    impl->view = MapViewOfFile(impl->mapping, FILE_MAP_ALL_ACCESS, 0, 0, kMapBytes);
    if (impl->view == nullptr) {
        return std::unexpected("MapViewOfFile failed: " + std::to_string(GetLastError()));
    }
    std::memset(impl->view, 0, kMapBytes);
    return SharedBlock(std::move(impl));
#else
    (void)name;
    return std::unexpected("shared memory protocol is Windows-only");
#endif
}

std::expected<SharedBlock, std::string> SharedBlock::open(std::string_view name) {
#if defined(_WIN32)
    auto impl = std::make_unique<Impl>();
    const std::wstring wide = to_wide(name);
    impl->mapping = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, wide.c_str());
    if (impl->mapping == nullptr) {
        return std::unexpected("OpenFileMappingW failed: " + std::to_string(GetLastError()));
    }
    impl->view = MapViewOfFile(impl->mapping, FILE_MAP_ALL_ACCESS, 0, 0, kMapBytes);
    if (impl->view == nullptr) {
        return std::unexpected("MapViewOfFile failed: " + std::to_string(GetLastError()));
    }
    return SharedBlock(std::move(impl));
#else
    (void)name;
    return std::unexpected("shared memory protocol is Windows-only");
#endif
}

void SharedBlock::initialize_header() {
    std::memset(impl_->view, 0, kMapBytes);
    write_at<uint32_t>(impl_->view, 0, kMagic);
    write_at<uint32_t>(impl_->view, 4, kProtocolVersion);
    write_at<int32_t>(impl_->view, 8, static_cast<int32_t>(Status::Starting));
}

bool SharedBlock::verify_header() const {
    return read_at<uint32_t>(impl_->view, 0) == kMagic &&
           read_at<uint32_t>(impl_->view, 4) == kProtocolVersion;
}

Status SharedBlock::status() const {
    return static_cast<Status>(read_at<int32_t>(impl_->view, 8));
}

void SharedBlock::set_status(Status value) {
    write_at<int32_t>(impl_->view, 8, static_cast<int32_t>(value));
}

std::string SharedBlock::status_text() const {
    const auto* text = static_cast<const char*>(impl_->view) + kStatusTextOffset;
    return std::string(text, strnlen(text, kStatusTextBytes));
}

void SharedBlock::set_status_text(std::string_view text) {
    auto* target = static_cast<unsigned char*>(impl_->view) + kStatusTextOffset;
    std::memset(target, 0, kStatusTextBytes);
    const size_t length = std::min<size_t>(text.size(), kStatusTextBytes - 1);
    std::memcpy(target, text.data(), length);
}

uint32_t SharedBlock::sequence() const { return read_at<uint32_t>(impl_->view, 12); }
void SharedBlock::set_sequence(uint32_t value) { write_at<uint32_t>(impl_->view, 12, value); }
uint32_t SharedBlock::response_sequence() const { return read_at<uint32_t>(impl_->view, 16); }
void SharedBlock::set_response_sequence(uint32_t value) { write_at<uint32_t>(impl_->view, 16, value); }
uint32_t SharedBlock::frames() const { return read_at<uint32_t>(impl_->view, 20); }
void SharedBlock::set_frames(uint32_t value) { write_at<uint32_t>(impl_->view, 20, value); }
uint32_t SharedBlock::sample_rate() const { return read_at<uint32_t>(impl_->view, 24); }
float SharedBlock::infer_ms() const { return read_at<float>(impl_->view, 56); }
void SharedBlock::set_infer_ms(float value) { write_at<float>(impl_->view, 56, value); }

ProcessParams SharedBlock::params() const {
    ProcessParams out;
    out.pitch = read_at<float>(impl_->view, 32);
    out.formant = read_at<float>(impl_->view, 36);
    out.index_rate = read_at<float>(impl_->view, 40);
    out.rms_mix = read_at<float>(impl_->view, 44);
    out.threshold = read_at<float>(impl_->view, 48);
    out.f0_method = static_cast<int32_t>(read_at<uint32_t>(impl_->view, 64));
    return out;
}

void SharedBlock::set_params(const ProcessParams& params) {
    write_at<float>(impl_->view, 32, params.pitch);
    write_at<float>(impl_->view, 36, params.formant);
    write_at<float>(impl_->view, 40, params.index_rate);
    write_at<float>(impl_->view, 44, params.rms_mix);
    write_at<float>(impl_->view, 48, params.threshold);
    write_at<uint32_t>(impl_->view, 64, static_cast<uint32_t>(params.f0_method));
}

float* SharedBlock::input() const {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(impl_->view) + kInputOffset);
}

float* SharedBlock::output() const {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(impl_->view) + kOutputOffset);
}

struct NamedEvent::Impl {
#if defined(_WIN32)
    HANDLE handle = nullptr;
#endif
};

NamedEvent::NamedEvent(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
NamedEvent::NamedEvent(NamedEvent&&) noexcept = default;
NamedEvent& NamedEvent::operator=(NamedEvent&&) noexcept = default;

NamedEvent::~NamedEvent() {
#if defined(_WIN32)
    if (impl_ && impl_->handle != nullptr) {
        CloseHandle(impl_->handle);
    }
#endif
}

std::expected<NamedEvent, std::string> NamedEvent::create(std::string_view name) {
#if defined(_WIN32)
    auto impl = std::make_unique<Impl>();
    const std::wstring wide = to_wide(name);
    impl->handle = CreateEventW(nullptr, FALSE, FALSE, wide.c_str());
    if (impl->handle == nullptr) {
        return std::unexpected("CreateEventW failed: " + std::to_string(GetLastError()));
    }
    return NamedEvent(std::move(impl));
#else
    (void)name;
    return std::unexpected("named events are Windows-only");
#endif
}

std::expected<NamedEvent, std::string> NamedEvent::open(std::string_view name) {
#if defined(_WIN32)
    auto impl = std::make_unique<Impl>();
    const std::wstring wide = to_wide(name);
    impl->handle = OpenEventW(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, wide.c_str());
    if (impl->handle == nullptr) {
        return std::unexpected("OpenEventW failed: " + std::to_string(GetLastError()));
    }
    return NamedEvent(std::move(impl));
#else
    (void)name;
    return std::unexpected("named events are Windows-only");
#endif
}

bool NamedEvent::wait(uint32_t timeout_ms) const {
#if defined(_WIN32)
    return WaitForSingleObject(impl_->handle, timeout_ms) == WAIT_OBJECT_0;
#else
    (void)timeout_ms;
    return false;
#endif
}

void NamedEvent::set() {
#if defined(_WIN32)
    SetEvent(impl_->handle);
#endif
}

}  // namespace rvc::worker
