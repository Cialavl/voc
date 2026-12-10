#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace rvc::io::process_detail {
struct Close {
    void operator()(HANDLE h) const noexcept { CloseHandle(h); }
};
using Handle = std::unique_ptr<void, Close>;

inline void check(BOOL ok, const char *what) {
    if (!ok)
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), what);
}
inline void transfer(HANDLE pipe, void *data, size_t length, bool writing) {
    auto *bytes = static_cast<std::byte *>(data);
    while (length) {
        const auto part = static_cast<DWORD>(std::min(length, size_t{1} << 20));
        DWORD count = 0;
        if (writing)
            check(WriteFile(pipe, bytes, part, &count, nullptr), "write child process pipe");
        else
            check(ReadFile(pipe, bytes, part, &count, nullptr), "read child process pipe");
        if (!count)
            throw std::runtime_error("Child process closed the pipe");
        bytes += count;
        length -= count;
    }
}
inline std::pair<Handle, Handle> make_pipe(SECURITY_ATTRIBUTES &security) {
    HANDLE reader = nullptr, writer = nullptr;
    check(CreatePipe(&reader, &writer, &security, 0), "create child process pipes");
    return {Handle(reader), Handle(writer)};
}
struct Attributes {
    std::vector<std::byte> storage;
    LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
    Attributes() {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        storage.resize(bytes);
        list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        check(InitializeProcThreadAttributeList(list, 1, 0, &bytes), "initialize child process handles");
    }
    ~Attributes() { DeleteProcThreadAttributeList(list); }
};
} // namespace rvc::io::process_detail
namespace rvc::io {
class NativeProcess {
  public:
    NativeProcess(const std::filesystem::path &exe, std::wstring arguments) {
        using namespace process_detail;
        auto command = L"\"" + exe.wstring() + L"\" " + arguments;
        SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        auto [child_in, input] = make_pipe(security);
        auto [output, child_out] = make_pipe(security);
        check(SetHandleInformation(input.get(), HANDLE_FLAG_INHERIT, 0), "protect child process input");
        check(SetHandleInformation(output.get(), HANDLE_FLAG_INHERIT, 0), "protect child process output");
        const auto null_device = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &security,
                                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(null_device != INVALID_HANDLE_VALUE, "open child process diagnostic handle");
        Handle diagnostics(null_device);
        HANDLE handles[]{child_in.get(), child_out.get(), diagnostics.get()};
        Attributes attributes;
        check(UpdateProcThreadAttribute(attributes.list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles,
                                        sizeof(handles), nullptr, nullptr),
              "set child process handles");
        STARTUPINFOEXW start{};
        start.StartupInfo.cb = sizeof(start);
        start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        start.StartupInfo.hStdInput = child_in.get();
        start.StartupInfo.hStdOutput = child_out.get();
        start.StartupInfo.hStdError = diagnostics.get();
        start.lpAttributeList = attributes.list;
        PROCESS_INFORMATION info{};
        check(CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE,
                             EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr, exe.parent_path().c_str(),
                             &start.StartupInfo, &info),
              "start child process worker");
        process_.reset(info.hProcess);
        CloseHandle(info.hThread);
        child_in.reset();
        child_out.reset();
        input_ = std::move(input);
        output_ = std::move(output);
    }
    NativeProcess(const NativeProcess &) = delete;
    NativeProcess &operator=(const NativeProcess &) = delete;
    ~NativeProcess() {
        input_.reset();
        output_.reset();
        if (process_ && WaitForSingleObject(process_.get(), 5000) == WAIT_TIMEOUT) {
            terminate();
            WaitForSingleObject(process_.get(), 5000);
        }
    }
    void send(const void *data, size_t n) {
        process_detail::transfer(input_.get(), const_cast<void *>(data), n, true);
    }
    void receive(void *data, size_t n) { process_detail::transfer(output_.get(), data, n, false); }
    void terminate() noexcept {
        if (process_)
            TerminateProcess(process_.get(), 1);
    }

  private:
    process_detail::Handle process_, input_, output_;
};
} // namespace rvc::io
