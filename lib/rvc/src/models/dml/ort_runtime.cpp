// ONNX Runtime 运行库动态加载（对应 ort_runtime.hpp）。
//
// 关键实测约束（wave1_dml-proto.md §1 / §8.4）：
//   * C:/Windows/System32/onnxruntime.dll 是 Windows ML 自带的 1.17.1；裸名 LoadLibrary 会优先
//     命中它（先于 PATH），随后 GetApi(20) 返回空。必须优先用绝对路径加载随包 1.20.1 DLL。
//   * DirectML EP 只有 DirectML 原生包导出 OrtSessionOptionsAppendExecutionProvider_DML；
//     普通 CPU 包的 DLL 没有该符号 → has_dml_provider()==false，调用方回退 CPU EP。
//   * DirectML 为 Windows 10 1903+/11 系统组件（System32/DirectML.dll），不随包分发。

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "ort_runtime.hpp"

#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace rvc::models::dml::detail {
namespace {

std::string utf8_from_wide(const std::wstring& text) {
    if (text.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                         nullptr, 0, nullptr, nullptr);
    if (size <= 0) {
        return {};
    }
    std::string result(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), size,
                        nullptr, nullptr);
    return result;
}

std::wstring module_path(HMODULE module) {
    std::wstring buffer(1024, L'\0');
    while (true) {
        const DWORD length =
            GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < buffer.size() - 1) {
            buffer.resize(length);
            return buffer;
        }
        if (buffer.size() > 32768) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::filesystem::path executable_dir() {
    const auto path = module_path(nullptr);
    if (path.empty()) {
        return {};
    }
    return std::filesystem::path(path).parent_path();
}

std::wstring ort_dll_from_environment() {
    // RVC_DML_ORT_DLL：开发期/用户显式指定 onnxruntime.dll（绝对路径优先）。
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetEnvironmentVariableW(L"RVC_DML_ORT_DLL", buffer.data(),
                                                 static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        return {};
    }
    buffer.resize(length);
    return buffer;
}

}  // namespace

std::string consume_status(const OrtApi* api, OrtStatus* status) {
    if (status == nullptr) {
        return {};
    }
    std::string message;
    if (api != nullptr && api->GetErrorMessage != nullptr) {
        const char* text = api->GetErrorMessage(status);
        if (text != nullptr) {
            message = text;
        }
    }
    if (api != nullptr && api->ReleaseStatus != nullptr) {
        api->ReleaseStatus(status);
    }
    if (message.empty()) {
        message = "未知 ONNX Runtime 错误";
    }
    return message;
}

OrtRuntime::Module::~Module() {
    if (handle != nullptr) {
        FreeLibrary(handle);
    }
}

std::optional<OrtRuntime::LoadedCandidate> OrtRuntime::try_load_candidate(
    const std::wstring& name_or_path, bool is_path, std::vector<OrtLoadAttempt>& attempts) {
    const std::string label = utf8_from_wide(name_or_path);
    HMODULE handle = nullptr;
    if (is_path) {
        handle = LoadLibraryExW(name_or_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    } else {
        handle = LoadLibraryW(name_or_path.c_str());
    }
    if (handle == nullptr) {
        attempts.push_back({label, std::format("LoadLibrary 失败（GetLastError={}）", GetLastError())});
        return std::nullopt;
    }
    using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
    const auto get_api_base =
        reinterpret_cast<GetApiBaseFn>(GetProcAddress(handle, "OrtGetApiBase"));
    if (get_api_base == nullptr) {
        attempts.push_back({label, "缺少导出符号 OrtGetApiBase（不是 ONNX Runtime DLL）"});
        FreeLibrary(handle);
        return std::nullopt;
    }
    const OrtApiBase* api_base = get_api_base();
    if (api_base == nullptr || api_base->GetVersionString == nullptr ||
        api_base->GetApi == nullptr) {
        attempts.push_back({label, "OrtApiBase 不完整（GetVersionString/GetApi 缺失）"});
        FreeLibrary(handle);
        return std::nullopt;
    }
    const std::string version = api_base->GetVersionString();
    const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
    if (api == nullptr) {
        attempts.push_back(
            {label, std::format("版本 {} 不提供 ORT_API_VERSION {}（需要 1.20.x 的 DirectML 原生包）",
                                version, ORT_API_VERSION)});
        FreeLibrary(handle);
        return std::nullopt;
    }
    LoadedCandidate candidate;
    candidate.handle = handle;
    candidate.version = version;
    candidate.path = utf8_from_wide(module_path(handle));
    return candidate;
}

std::expected<std::unique_ptr<OrtRuntime>, std::string> OrtRuntime::load(
    const std::filesystem::path& explicit_dll, const std::filesystem::path& rvc_root,
    const std::filesystem::path& onnx_root, std::vector<std::string>& warnings) {
    std::vector<std::pair<std::wstring, bool>> candidates;
    const auto add_path = [&candidates](const std::filesystem::path& path) {
        if (!path.empty()) {
            candidates.emplace_back(path.wstring(), true);
        }
    };

    // 1) --dml-ort-dll / RVC_DML_ORT_DLL（显式指定，最高优先级）。
    std::filesystem::path explicit_path = explicit_dll;
    if (explicit_path.empty()) {
        const std::wstring from_env = ort_dll_from_environment();
        if (!from_env.empty()) {
            explicit_path = std::filesystem::path(from_env);
            candidates.emplace_back(from_env, true);
        }
    } else {
        add_path(explicit_path);
    }
    // 2) exe 同目录（发布形态：onnxruntime.dll 与 exe 放一起）。
    const auto exe_dir = executable_dir();
    add_path(exe_dir / "onnxruntime.dll");
    // 3) <rvc_root>/assets/onnx/onnxruntime.dll（资产目录内自带运行库）。
    if (!rvc_root.empty()) {
        add_path(rvc_root / "assets" / "onnx" / "onnxruntime.dll");
    }
    // 4) 显式 --onnx-dir 目录（> 与 3 相同；> 不同时也给一次机会）。
    if (!onnx_root.empty()) {
        add_path(onnx_root / "onnxruntime.dll");
    }
    // 5) 开发期：本工作区 foxjoy ORT 包（out/tmp/gsv_foxjoy/runtime/dml/runtimes/win-x64/native）。
    if (!exe_dir.empty()) {
        add_path(exe_dir / ".." / "tmp" / "gsv_foxjoy" / "runtime" / "dml" / "runtimes" / "win-x64" /
                 "native" / "onnxruntime.dll");
        add_path(exe_dir / ".." / ".." / "out" / "tmp" / "gsv_foxjoy" / "runtime" / "dml" /
                 "runtimes" / "win-x64" / "native" / "onnxruntime.dll");
    }
    // 6) 系统搜索（可能命中 System32 的 1.17.1：版本校验会拒绝，不会混用 ABI）。
    candidates.emplace_back(L"onnxruntime.dll", false);

    std::vector<OrtLoadAttempt> attempts;
    std::unique_ptr<OrtRuntime> runtime;
    for (const auto& [name, is_path] : candidates) {
        auto candidate = try_load_candidate(name, is_path, attempts);
        if (!candidate) {
            continue;
        }
        runtime = std::unique_ptr<OrtRuntime>(new OrtRuntime());
        runtime->module_.handle = candidate->handle;
        runtime->version_ = candidate->version;
        runtime->dll_path_ = candidate->path;

        using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
        const auto get_api_base =
            reinterpret_cast<GetApiBaseFn>(GetProcAddress(candidate->handle, "OrtGetApiBase"));
        runtime->api_base_ = get_api_base != nullptr ? get_api_base() : nullptr;
        runtime->api_ = runtime->api_base_ != nullptr && runtime->api_base_->GetApi != nullptr
                            ? runtime->api_base_->GetApi(ORT_API_VERSION)
                            : nullptr;
        if (runtime->api_ == nullptr) {
            // try_load_candidate 已校验过 API，这里只是防御性检查；继续尝试下一个候选。
            attempts.push_back({candidate->path, "GetApi(ORT_API_VERSION) 二次校验失败"});
            runtime.reset();
            continue;
        }
        Ort::InitApi(runtime->api_);
        runtime->dml_append_ = reinterpret_cast<AppendDmlFn>(
            GetProcAddress(candidate->handle, "OrtSessionOptionsAppendExecutionProvider_DML"));
        runtime->cpu_append_ = reinterpret_cast<AppendCpuFn>(
            GetProcAddress(candidate->handle, "OrtSessionOptionsAppendExecutionProvider_CPU"));
        if (runtime->cpu_append_ == nullptr) {
            attempts.push_back({candidate->path, "缺少 CPU EP 导出符号（DLL 不完整）"});
            runtime.reset();
            continue;
        }
        runtime->env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "rvc_dml");
        break;
    }

    if (!runtime) {
        std::string message =
            "无法加载可用的 onnxruntime.dll（需要 DirectML 1.20.x，提供 ORT_API_VERSION 20）：\n";
        for (const auto& attempt : attempts) {
            message += std::format("  - {}：{}\n", attempt.candidate, attempt.error);
        }
        message +=
            "可把 Microsoft.ML.OnnxRuntime.DirectML 1.20.1 的 onnxruntime.dll 放到 exe 同目录、"
            "<rvc_root>/assets/onnx/，或用 --dml-ort-dll / 环境变量 RVC_DML_ORT_DLL 指定绝对路径。";
        return std::unexpected(message);
    }

    if (!explicit_path.empty() && runtime->dll_path_ != utf8_from_wide(explicit_path.wstring())) {
        warnings.push_back(std::format(
            "显式指定的 ORT DLL 不可用（{}），已改用 {}（版本 {}）", explicit_path.string(),
            runtime->dll_path_, runtime->version_));
    }
    if (!runtime->has_dml_provider()) {
        warnings.push_back(std::format(
            "onnxruntime.dll {} 不含 DirectML EP（普通 CPU 包）；DML 会话将退回 CPU EP（仍然可用，"
            "但不会用到显卡）。请换用 Microsoft.ML.OnnxRuntime.DirectML 1.20.x 原生包。",
            runtime->version_));
    }
    return runtime;
}

bool OrtRuntime::append_dml_providers(Ort::SessionOptions& options, int adapter_index,
                                      std::string& reason) const {
    if (dml_append_ == nullptr) {
        reason = "onnxruntime.dll 未导出 OrtSessionOptionsAppendExecutionProvider_DML（不是 DirectML 包）";
        return false;
    }
    // DML EP 不支持内存复用（mem pattern），并要求顺序执行；与 gsv_cpp FoxJoy 的 DML 集成一致。
    options.DisableMemPattern();
    options.SetExecutionMode(ORT_SEQUENTIAL);
    OrtStatus* status = dml_append_(static_cast<OrtSessionOptions*>(options), adapter_index);
    if (status != nullptr) {
        reason = std::format("追加 DirectML EP 失败：{}", consume_status(api_, status));
        return false;
    }
    // DML 不支持的算子回退 CPU（等价 Python providers=["DmlExecutionProvider","CPUExecutionProvider"]）。
    OrtStatus* cpu_status = cpu_append_(static_cast<OrtSessionOptions*>(options));
    if (cpu_status != nullptr) {
        reason = std::format("DirectML 之后的 CPU EP 追加失败：{}", consume_status(api_, cpu_status));
        return false;
    }
    return true;
}

void OrtRuntime::append_cpu_provider(Ort::SessionOptions& options) const {
    if (cpu_append_ == nullptr) {
        throw std::runtime_error("onnxruntime.dll 未导出 CPU EP 追加符号");
    }
    OrtStatus* status = cpu_append_(static_cast<OrtSessionOptions*>(options));
    if (status != nullptr) {
        throw std::runtime_error(std::format("追加 CPU EP 失败：{}", consume_status(api_, status)));
    }
}

OrtRuntime::~OrtRuntime() = default;

}  // namespace rvc::models::dml::detail
