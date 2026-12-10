#pragma once
// ONNX Runtime 运行库的动态加载 / 版本校验 / Execution Provider 选择（内部头文件）。
//
// 与 wave1_dml-proto.md §8.4 的结论一致：
//   1. 必须按**绝对路径**加载随包分发的 1.20.1 DLL —— C:/Windows/System32/onnxruntime.dll
//      是 Windows ML 自带的 1.17.1，裸名 LoadLibrary 会优先命中它（实测 API 20 取不到）。
//   2. DML EP 通过导出符号 OrtSessionOptionsAppendExecutionProvider_DML 追加（不链 import lib）。
//   3. DML 会话必须 DisableMemPattern + ORT_SEQUENTIAL（与 gsv_cpp FoxJoy DML 集成同口径），
//      并追加 CPU EP 作为 DML 不支持的算子的回退（等价 Python providers=[Dml, CPU]）。

// HMODULE（Module::handle）需要 windows.h；放在 ORT 头文件之前，并关闭 min/max 宏避免污染。
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "ort_headers.hpp"
#include "dml_abi.h"

#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rvc::models::dml::detail {

/// 一个候选 DLL 的加载/校验尝试（失败时进错误信息，便于排查 System32 抢占等问题）。
struct OrtLoadAttempt {
    std::string candidate;
    std::string error;
};

/// 进程内 ONNX Runtime 运行库（非线程安全；加载后只读）。
struct OrtRuntime {
    /// 按顺序搜索并加载：explicit_dll（--dml-ort-dll 或 RVC_DML_ORT_DLL）→ exe 同目录 →
    /// <rvc_root>/assets/onnx → <onnx_root> → 开发期 out/tmp/gsv_foxjoy/... → 系统搜索。
    /// 失败返回错误（列出全部候选与原因）；成功时 warnings 里可能有「显式 DLL 不可用已改用 X」。
    static std::expected<std::unique_ptr<OrtRuntime>, std::string> load(
        const std::filesystem::path& explicit_dll,
        const std::filesystem::path& rvc_root,
        const std::filesystem::path& onnx_root,
        std::vector<std::string>& warnings);

    ~OrtRuntime();
    OrtRuntime(const OrtRuntime&) = delete;
    OrtRuntime& operator=(const OrtRuntime&) = delete;

    [[nodiscard]] const std::string& version() const { return version_; }
    [[nodiscard]] const std::string& dll_path() const { return dll_path_; }
    [[nodiscard]] Ort::Env& env() { return *env_; }

    /// onnxruntime.dll 是否导出 DML EP 的追加函数（DML 包才有）。
    [[nodiscard]] bool has_dml_provider() const {
        return dml_.supports && dml_.append && dml_.supports(module_.handle);
    }

    /// 追加 DML EP + CPU EP 回退。DML 符号缺失/OrtStatus 错误时返回 false 并给出 reason
    /// （调用方改用纯 CPU EP）。成功返回 true。
    bool append_dml_providers(Ort::SessionOptions& options, int adapter_index,
                              std::string& reason) const;

    /// 追加 CPU EP；失败抛 std::runtime_error（内存分配/符号缺失）。
    void append_cpu_provider(Ort::SessionOptions& options) const;

 private:
    struct Module {
        HMODULE handle = nullptr;
        ~Module();
    };

    struct LoadedCandidate {
        HMODULE handle = nullptr;
        std::string version;
        std::string path;
    };

    OrtRuntime() = default;
    /// 加载单个候选并校验 OrtGetApiBase / GetVersionString / GetApi(ORT_API_VERSION)。
    /// 失败返回 nullopt 并把原因追加进 attempts（不抛异常）。
    static std::optional<LoadedCandidate> try_load_candidate(const std::wstring& name_or_path,
                                                             bool is_path,
                                                             std::vector<OrtLoadAttempt>& attempts);

    /// 声明顺序即析构逆序：module_ 最先声明 → 最后销毁（Env/session 必须先于 FreeLibrary）。
    Module module_;
    Module dml_module_;
    const OrtApiBase* api_base_ = nullptr;
    const OrtApi* api_ = nullptr;
    using AppendCpuFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*);
    VocOrtDmlProvider dml_{};
    AppendCpuFn cpu_append_ = nullptr;
    std::string version_;
    std::string dll_path_;
    std::unique_ptr<Ort::Env> env_;
};

/// 把 OrtStatus 转成可读错误串并释放它（不抛异常）。
std::string consume_status(const OrtApi* api, OrtStatus* status);

}  // namespace rvc::models::dml::detail
