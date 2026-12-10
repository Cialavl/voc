#include "model/native_cuda_pipe.hpp"
#include "core/paths.hpp"
#include "rvc/io/native_process.hpp"

namespace gsv::model {
struct NativeCudaPipe::Impl {
    rvc::io::NativeProcess process;
    Impl(const std::filesystem::path &exe, std::wstring arguments) : process(exe, std::move(arguments)) {}
};
std::filesystem::path NativeCudaPipe::executable(const wchar_t *name) {
    const auto relative = std::filesystem::path(L"hubert-cu128") / name;
    const auto beside_host = core::executable_dir() / relative;
    if (std::filesystem::is_regular_file(beside_host))
        return beside_host;
    // A desktop host may load gsv_gpu.dll from a separate GPU package.
    static const wchar_t address_in_module = 0;
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           &address_in_module, &module)) {
        std::wstring path(1024, L'\0');
        for (;;) {
            const auto n = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
            if (!n)
                break;
            if (n < path.size()) {
                path.resize(n);
                return std::filesystem::path(path).parent_path() / relative;
            }
            path.resize(path.size() * 2);
        }
    }
    return beside_host;
}
NativeCudaPipe::NativeCudaPipe(const std::filesystem::path &exe, const std::filesystem::path &model, int index,
                               bool half, const std::filesystem::path &vq) {
    auto args = L"\"" + std::filesystem::absolute(model).wstring() + L"\" " + std::to_wstring(index) +
                (half ? L" fp16" : L" fp32");
    if (!vq.empty())
        args += L" \"" + std::filesystem::absolute(vq).wstring() + L"\"";
    impl_ = std::make_unique<Impl>(exe, std::move(args));
}
NativeCudaPipe::~NativeCudaPipe() = default;
void NativeCudaPipe::send(const void *bytes, size_t count) { impl_->process.send(bytes, count); }
void NativeCudaPipe::receive(void *bytes, size_t count) { impl_->process.receive(bytes, count); }
hubert_wire::Response NativeCudaPipe::header() {
    hubert_wire::Response reply;
    receive(&reply, sizeof(reply));
    if (reply.channels == -1 && reply.frames >= 0 && reply.frames <= 65536) {
        std::string message(static_cast<size_t>(reply.frames), '\0');
        receive(message.data(), message.size());
        throw std::runtime_error("Native CUDA worker: " + message);
    }
    return reply;
}
} // namespace gsv::model
