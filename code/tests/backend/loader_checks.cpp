#include <windows.h>

import std;
import voc.inference.service.runtime;

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

template<class Function>
void run_thread(Function&& function) {
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            function();
        } catch (...) {
            error = std::current_exception();
        }
    });
    worker.join();
    if (error) std::rethrow_exception(error);
}

std::optional<std::wstring> read_env(const wchar_t* name) {
    wchar_t buffer[32768]{};
    SetLastError(ERROR_SUCCESS);
    const DWORD n = GetEnvironmentVariableW(name, buffer, static_cast<DWORD>(std::size(buffer)));
    if (n == 0) return std::nullopt;
    if (n < std::size(buffer)) return std::wstring(buffer, n);
    std::wstring value(n, L'\0');
    const DWORD m = GetEnvironmentVariableW(name, value.data(), static_cast<DWORD>(value.size()));
    if (m == 0 || m >= value.size()) return std::nullopt;
    value.resize(m);
    return value;
}

class EnvOverride {
public:
    explicit EnvOverride(const wchar_t* name, std::optional<std::wstring> value = std::nullopt)
        : name_(name), original_(read_env(name)) {
        assign(value);
    }
    ~EnvOverride() {
        SetEnvironmentVariableW(name_.c_str(), original_ ? original_->c_str() : nullptr);
    }
    EnvOverride(const EnvOverride&) = delete;
    EnvOverride& operator=(const EnvOverride&) = delete;

    void assign(const std::optional<std::wstring>& value) {
        if (!SetEnvironmentVariableW(name_.c_str(), value ? value->c_str() : nullptr))
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "SetEnvironmentVariableW failed");
    }

private:
    std::wstring name_;
    std::optional<std::wstring> original_;
};

struct EnvironmentIsolation {
    EnvOverride disable{L"VOC_DISABLE_GPU_MODULE"};
    EnvOverride whisper{L"VOC_GPU_DLL"};
    EnvOverride gsv{L"GSV_GPU_DLL"};
    EnvOverride rvc{L"VOC_RVC_GPU_DLL"};
    EnvOverride realtime{L"VOC_RVC_REALTIME_GPU_DLL"};
    EnvOverride train{L"VOC_RVC_TRAIN_GPU_DLL"};
};

class TempDirectory {
public:
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto root = std::filesystem::temp_directory_path() /
            (L"voc-loader-checks-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(stamp));
        std::error_code error;
        const bool created = std::filesystem::create_directory(root, error);
        if (!created || error) throw std::system_error(error, "create loader check temp directory");
        path_ = root;
    }
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

std::filesystem::path fixture_directory(const char* argument) {
    if (argument != nullptr && *argument != '\0') return std::filesystem::path(argument);
    wchar_t exe[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
    if (n == 0 || n >= std::size(exe)) throw std::runtime_error("cannot locate loader check executable");
    return std::filesystem::path(std::wstring(exe, n)).parent_path() / L"loader_fixtures";
}

using FixtureCountFn = long (*)();

long fixture_open_count(const std::filesystem::path& fixture) {
    const HMODULE module = LoadLibraryW(fixture.c_str());
    if (module == nullptr)
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "load fixture DLL for open counter");
    struct Unload {
        HMODULE module;
        ~Unload() { FreeLibrary(module); }
    } unload{module};
    const auto function = reinterpret_cast<FixtureCountFn>(GetProcAddress(module, "fixture_open_count"));
    if (function == nullptr) throw std::runtime_error("fixture_open_count export missing");
    return function();
}

struct GsvEntryAbi {
    using Function = int (*)();
    static constexpr auto backend = VOC_INFERENCE_GSV;
    static constexpr auto name = "fixture_entry";
};
struct RvcEntryAbi {
    using Function = int (*)();
    static constexpr auto backend = VOC_INFERENCE_RVC;
    static constexpr auto name = "fixture_entry";
};
struct RealtimeEntryAbi {
    using Function = int (*)();
    static constexpr auto backend = VOC_INFERENCE_RVC_REALTIME;
    static constexpr auto name = "fixture_entry";
};
struct TrainingEntryAbi {
    using Function = int (*)();
    static constexpr auto backend = VOC_INFERENCE_RVC_TRAINING;
    static constexpr auto name = "fixture_entry";
};
struct MissingExportAbi {
    using Function = int (*)();
    static constexpr auto backend = VOC_INFERENCE_RVC_TRAINING;
    static constexpr auto name = "fixture_missing_symbol";
};

void check_disabled(const std::filesystem::path& ok_fixture) {
    using namespace voc::inference;
    EnvOverride disable(L"VOC_DISABLE_GPU_MODULE", std::wstring(L"1"));
    EnvOverride gsv(L"GSV_GPU_DLL", ok_fixture.wstring());
    const long baseline = fixture_open_count(ok_fixture);
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV, ok_fixture.parent_path());
    require(!library, "disabled loader opened a module");
    auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::Disabled, "disabled diagnostic kind wrong");
    require(diagnostic.win32_error == 0 && diagnostic.candidate.empty() && diagnostic.missing_export.empty(),
            "disabled diagnostic carries unexpected fields");
    require(describe(diagnostic) == "disabled", "disabled description wrong");
    require(voc::gpu::entry<GsvEntryAbi>() == nullptr, "disabled entry returned a function");
    diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::Disabled && describe(diagnostic) == "disabled",
            "disabled entry diagnostic wrong");
    require(fixture_open_count(ok_fixture) == baseline, "disabled lookup invoked the plugin handshake");
    {
        EnvOverride enabled(L"VOC_DISABLE_GPU_MODULE", std::wstring(L"0"));
        require(!voc::gpu::disabled(), "VOC_DISABLE_GPU_MODULE=0 must not disable the loader");
    }
}

void check_unknown_backend() {
    using namespace voc::inference;
    auto library = voc::gpu::RuntimeLibrary::open_engine(static_cast<VocInferenceBackend>(999));
    require(!library, "unknown backend id should not open a module");
    const auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::UnknownBackend, "unknown backend diagnostic lost");
    require(diagnostic.win32_error == 0 && diagnostic.candidate.empty() && diagnostic.missing_export.empty(),
            "unknown backend diagnostic carries unexpected fields");
    require(describe(diagnostic) == "unknown-backend", "unknown backend description differs");
}

void check_invalid_candidate() {
    using namespace voc::inference;
    // NoCandidate needs GetModuleFileNameW(nullptr) to fail, which public API
    // cannot trigger in a normal process. InvalidCandidate is reachable with an
    // overlong relative override: GetFullPathNameW/absolute fails on this host.
    const std::wstring overlong(32766, L'a');
    std::error_code expected_error;
    (void)std::filesystem::absolute(std::filesystem::path(overlong), expected_error);
    require(static_cast<bool>(expected_error), "host unexpectedly accepted the overlong candidate");
    EnvOverride gsv(L"GSV_GPU_DLL", overlong);
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!library, "invalid candidate opened a module");
    const auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::InvalidCandidate, "invalid candidate diagnostic kind wrong");
    require(diagnostic.candidate.wstring() == overlong, "invalid candidate path not preserved");
    require(diagnostic.win32_error == static_cast<unsigned long>(expected_error.value()) && diagnostic.win32_error != 0,
            "invalid candidate win32 code differs");
    require(diagnostic.missing_export.empty(), "invalid candidate recorded a missing export");
    require(describe(diagnostic).starts_with("invalid-candidate ["), "invalid candidate description wrong");
}

void check_module_load_failed(const std::filesystem::path& temp_root) {
    using namespace voc::inference;
    const auto missing_a = temp_root / L"voc_loader_missing_a.dll";
    const auto missing_b = temp_root / L"voc_loader_missing_b.dll";
    const auto expected_a = std::filesystem::absolute(missing_a);
    const auto expected_b = std::filesystem::absolute(missing_b);
    EnvOverride gsv(L"GSV_GPU_DLL", missing_a.wstring());
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!library, "missing DLL unexpectedly opened");
    auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::ModuleLoadFailed, "missing DLL diagnostic kind wrong");
    require(diagnostic.win32_error == ERROR_MOD_NOT_FOUND, "missing DLL win32 code changed");
    require(diagnostic.candidate == expected_a, "missing DLL diagnostic lost its candidate path");
    require(diagnostic.missing_export.empty(), "missing DLL diagnostic recorded a missing export");
    const auto text = describe(diagnostic);
    require(text.starts_with("module-load-failed [") && text.ends_with("(win32=126)"),
            "missing DLL description does not match kind/candidate/win32");
    gsv.assign(missing_b.wstring());
    library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!library, "second missing DLL unexpectedly opened");
    diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::ModuleLoadFailed && diagnostic.win32_error == ERROR_MOD_NOT_FOUND,
            "repeated open failure diagnostic stale");
    require(diagnostic.candidate == expected_b, "repeated open failure kept the previous candidate path");
}

void check_missing_handshake(const std::filesystem::path& no_handshake_fixture) {
    using namespace voc::inference;
    const auto expected = std::filesystem::absolute(no_handshake_fixture);
    EnvOverride gsv(L"GSV_GPU_DLL", no_handshake_fixture.wstring());
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!library, "DLL without a handshake unexpectedly opened");
    const auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::MissingHandshake, "missing handshake diagnostic kind wrong");
    require(diagnostic.win32_error == ERROR_PROC_NOT_FOUND, "missing handshake win32 code wrong");
    require(diagnostic.candidate == expected, "missing handshake diagnostic lost its candidate path");
    require(diagnostic.missing_export.empty(), "missing handshake is not a missing entry export");
    const auto text = describe(diagnostic);
    require(text.starts_with("missing-handshake [") && text.ends_with("(win32=127)"),
            "missing handshake description does not match kind/candidate/win32");
}

void check_capability_rejected(const std::filesystem::path& reject_fixture) {
    using namespace voc::inference;
    const auto expected = std::filesystem::absolute(reject_fixture);
    EnvOverride gsv(L"GSV_GPU_DLL", reject_fixture.wstring());
    auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!library, "rejected handshake unexpectedly opened");
    const auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::AbiOrCapabilityRejected, "rejected handshake diagnostic kind wrong");
    require(diagnostic.win32_error == ERROR_NOT_SUPPORTED, "rejected handshake win32 code lost the fixture error");
    require(diagnostic.candidate == expected, "rejected handshake diagnostic lost its candidate path");
    require(diagnostic.missing_export.empty(), "rejected handshake recorded a missing export");
    const auto text = describe(diagnostic);
    require(text.starts_with("abi-or-capability-rejected [") && text.ends_with("(win32=50)"),
            "rejected handshake description does not match kind/candidate/win32");
}

void check_open_success_clears_diagnostic(const std::filesystem::path& temp_root,
                                          const std::filesystem::path& ok_fixture) {
    using namespace voc::inference;
    const auto missing_path = temp_root / L"voc_loader_missing_direct.dll";
    EnvOverride gsv(L"GSV_GPU_DLL", missing_path.wstring());
    auto failed = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!failed && voc::gpu::last_load_diagnostic().kind == LoadFailure::ModuleLoadFailed,
            "setup failure diagnostic missing before success check");
    const long baseline = fixture_open_count(ok_fixture);
    gsv.assign(ok_fixture.wstring());
    auto opened = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(bool(opened), "valid fixture did not open through GSV_GPU_DLL");
    require(!static_cast<bool>(voc::gpu::last_load_diagnostic()), "successful open did not clear the diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "successful open did not invoke the handshake once");
    require(std::filesystem::equivalent(opened.path(), ok_fixture), "opened library path differs from fixture path");
}

void check_entry_open_failures(const std::filesystem::path& reject_fixture,
                               const std::filesystem::path& no_handshake_fixture) {
    using namespace voc::inference;
    EnvOverride rvc(L"VOC_RVC_GPU_DLL", reject_fixture.wstring());
    require(voc::gpu::entry<RvcEntryAbi>() == nullptr, "entry accepted a rejected handshake");
    auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::AbiOrCapabilityRejected &&
            diagnostic.win32_error == ERROR_NOT_SUPPORTED &&
            diagnostic.candidate == std::filesystem::absolute(reject_fixture),
            "entry did not surface the rejected handshake reason");
    rvc.assign(no_handshake_fixture.wstring());
    require(voc::gpu::entry<RvcEntryAbi>() == nullptr, "entry accepted a DLL without a handshake");
    diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::MissingHandshake &&
            diagnostic.win32_error == ERROR_PROC_NOT_FOUND &&
            diagnostic.candidate == std::filesystem::absolute(no_handshake_fixture),
            "failed entry open was cached or lost its fresh diagnostic");
}

void check_entry_recovery_and_single_open(const std::filesystem::path& temp_root,
                                          const std::filesystem::path& ok_fixture) {
    using namespace voc::inference;
    const auto missing_a = temp_root / L"voc_loader_entry_missing_a.dll";
    const auto missing_b = temp_root / L"voc_loader_entry_missing_b.dll";
    EnvOverride gsv(L"GSV_GPU_DLL", missing_a.wstring());
    require(voc::gpu::entry<GsvEntryAbi>() == nullptr, "entry unexpectedly succeeded for a missing DLL");
    auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::ModuleLoadFailed &&
            diagnostic.win32_error == ERROR_MOD_NOT_FOUND &&
            diagnostic.candidate == std::filesystem::absolute(missing_a),
            "first entry failure diagnostic wrong");
    gsv.assign(missing_b.wstring());
    require(voc::gpu::entry<GsvEntryAbi>() == nullptr, "second entry failure unexpectedly succeeded");
    diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::ModuleLoadFailed &&
            diagnostic.candidate == std::filesystem::absolute(missing_b),
            "repeated entry failure kept a stale diagnostic or cached the failure");
    const long baseline = fixture_open_count(ok_fixture);
    gsv.assign(ok_fixture.wstring());
    auto function = voc::gpu::entry<GsvEntryAbi>();
    require(function != nullptr, "entry did not recover after an earlier failed open");
    require(function() == 4242, "fixture entry returned the wrong value");
    require(!static_cast<bool>(voc::gpu::last_load_diagnostic()), "successful entry did not clear the diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "successful entry did not handshake exactly once");
    for (int i = 0; i < 4; ++i) {
        auto again = voc::gpu::entry<GsvEntryAbi>();
        require(again == function && again() == 4242, "cached entry lookup changed or failed");
        require(!static_cast<bool>(voc::gpu::last_load_diagnostic()), "repeated successful entry left a diagnostic");
    }
    require(fixture_open_count(ok_fixture) == baseline + 1, "cached entry reloaded the module");
    {
        EnvOverride disable(L"VOC_DISABLE_GPU_MODULE", std::wstring(L"1"));
        require(voc::gpu::entry<GsvEntryAbi>() == nullptr, "disabled entry returned a cached function");
        diagnostic = voc::gpu::last_load_diagnostic();
        require(diagnostic.kind == LoadFailure::Disabled && describe(diagnostic) == "disabled",
                "disabled entry diagnostic wrong after a previous success");
        require(fixture_open_count(ok_fixture) == baseline + 1, "disabled entry invoked the module");
    }
    auto reenabled = voc::gpu::entry<GsvEntryAbi>();
    require(reenabled == function, "re-enabled entry did not reuse the cached module");
    require(!static_cast<bool>(voc::gpu::last_load_diagnostic()), "re-enabled cached entry did not clear the diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "re-enabled entry reloaded the module");
}

void check_entry_missing_export(const std::filesystem::path& ok_fixture) {
    using namespace voc::inference;
    const auto expected = std::filesystem::absolute(ok_fixture);
    EnvOverride train(L"VOC_RVC_TRAIN_GPU_DLL", ok_fixture.wstring());
    const long baseline = fixture_open_count(ok_fixture);
    require(voc::gpu::entry<MissingExportAbi>() == nullptr, "missing export returned a function");
    auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::MissingExport, "missing export diagnostic kind wrong");
    require(diagnostic.win32_error == ERROR_PROC_NOT_FOUND, "missing export win32 code wrong");
    require(diagnostic.candidate == expected, "missing export diagnostic lost its module path");
    require(diagnostic.missing_export == "fixture_missing_symbol", "missing export diagnostic lost its symbol name");
    const auto text = describe(diagnostic);
    require(text.starts_with("missing-export [") && text.ends_with("(win32=127, export=fixture_missing_symbol)"),
            "missing export description does not match kind/candidate/win32/symbol");
    require(fixture_open_count(ok_fixture) == baseline + 1, "missing export lookup did not open the module once");
    require(voc::gpu::entry<MissingExportAbi>() == nullptr, "second missing export lookup returned a function");
    diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::MissingExport && diagnostic.candidate == expected &&
            diagnostic.missing_export == "fixture_missing_symbol", "repeated missing export diagnostic stale");
    require(fixture_open_count(ok_fixture) == baseline + 1, "repeated missing export reopened the module");
    run_thread([&] {
        require(voc::gpu::entry<MissingExportAbi>() == nullptr, "worker missing export returned a function");
        const auto worker_diagnostic = voc::gpu::last_load_diagnostic();
        require(worker_diagnostic.kind == LoadFailure::MissingExport &&
                worker_diagnostic.win32_error == ERROR_PROC_NOT_FOUND &&
                worker_diagnostic.candidate == expected &&
                worker_diagnostic.missing_export == "fixture_missing_symbol",
                "cached module missing export did not refresh the worker thread diagnostic");
    });
    require(voc::gpu::last_load_diagnostic().kind == LoadFailure::MissingExport,
            "worker missing export lookup changed the main thread diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "cross-thread missing export reopened the module");
    auto function = voc::gpu::entry<TrainingEntryAbi>();
    require(function != nullptr && function() == 4242, "sibling export from the cached module failed");
    require(!static_cast<bool>(voc::gpu::last_load_diagnostic()), "sibling export success did not clear the diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "sibling export reopened the module");
}

void check_thread_isolation(const std::filesystem::path& temp_root,
                            const std::filesystem::path& ok_fixture) {
    using namespace voc::inference;
    const auto missing_a = temp_root / L"voc_loader_thread_missing_a.dll";
    const auto missing_b = temp_root / L"voc_loader_thread_missing_b.dll";
    const auto missing_c = temp_root / L"voc_loader_thread_missing_c.dll";
    const auto expected_a = std::filesystem::absolute(missing_a);
    const auto expected_b = std::filesystem::absolute(missing_b);
    const auto expected_c = std::filesystem::absolute(missing_c);
    EnvOverride gsv(L"GSV_GPU_DLL", missing_a.wstring());
    EnvOverride rvc(L"VOC_RVC_GPU_DLL", missing_b.wstring());
    EnvOverride realtime(L"VOC_RVC_REALTIME_GPU_DLL", missing_c.wstring());
    auto failed = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV);
    require(!failed, "thread isolation setup unexpectedly opened a module");
    require(voc::gpu::last_load_diagnostic().candidate == expected_a,
            "main thread setup diagnostic missing");
    run_thread([&] {
        require(!static_cast<bool>(voc::gpu::last_load_diagnostic()),
                "new thread inherited another thread's diagnostic");
        auto library = voc::gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_RVC);
        require(!library, "missing RVC DLL unexpectedly opened");
        const auto diagnostic = voc::gpu::last_load_diagnostic();
        require(diagnostic.kind == LoadFailure::ModuleLoadFailed &&
                diagnostic.win32_error == ERROR_MOD_NOT_FOUND && diagnostic.candidate == expected_b,
                "worker open failure diagnostic wrong");
    });
    require(voc::gpu::last_load_diagnostic().kind == LoadFailure::ModuleLoadFailed &&
            voc::gpu::last_load_diagnostic().candidate == expected_a,
            "worker open failure overwrote the main thread diagnostic");
    run_thread([&] {
        require(voc::gpu::entry<RealtimeEntryAbi>() == nullptr, "worker entry unexpectedly succeeded");
        const auto diagnostic = voc::gpu::last_load_diagnostic();
        require(diagnostic.kind == LoadFailure::ModuleLoadFailed &&
                diagnostic.win32_error == ERROR_MOD_NOT_FOUND && diagnostic.candidate == expected_c,
                "worker entry failure diagnostic wrong");
    });
    require(voc::gpu::last_load_diagnostic().candidate == expected_a,
            "worker entry failure overwrote the main thread diagnostic");

    realtime.assign(ok_fixture.wstring());
    const long baseline = fixture_open_count(ok_fixture);
    constexpr int thread_count = 8;
    std::atomic<int> arrived{0};
    std::atomic<bool> go{false};
    std::vector<int (*)()> results(thread_count, nullptr);
    std::vector<std::exception_ptr> errors(thread_count);
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    for (int i = 0; i < thread_count; ++i) {
        workers.emplace_back([&, i] {
            try {
                arrived.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                require(!static_cast<bool>(voc::gpu::last_load_diagnostic()),
                        "fresh worker inherited a diagnostic before entry lookup");
                auto function = voc::gpu::entry<RealtimeEntryAbi>();
                require(function != nullptr && function() == 4242, "concurrent entry lookup failed");
                require(!static_cast<bool>(voc::gpu::last_load_diagnostic()),
                        "successful entry left a diagnostic on the worker");
                results[static_cast<std::size_t>(i)] = function;
            } catch (...) {
                errors[static_cast<std::size_t>(i)] = std::current_exception();
            }
        });
    }
    while (arrived.load(std::memory_order_acquire) != thread_count) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
    for (auto function : results)
        require(function != nullptr && function == results.front(), "workers observed different entry pointers");
    require(fixture_open_count(ok_fixture) == baseline + 1, "concurrent successful entry did not handshake once");
    require(voc::gpu::last_load_diagnostic().candidate == expected_a,
            "worker success cleared the main thread diagnostic");
    auto cached = voc::gpu::entry<RealtimeEntryAbi>();
    require(cached == results.front() && cached() == 4242, "main thread did not reuse the worker-cached entry");
    require(!static_cast<bool>(voc::gpu::last_load_diagnostic()),
            "cached cross-thread success did not clear the main thread diagnostic");
    require(fixture_open_count(ok_fixture) == baseline + 1, "cross-thread cached entry reloaded the module");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto fixtures = fixture_directory(argc > 1 ? argv[1] : nullptr);
        const auto ok_fixture = fixtures / L"voc_loader_fixture_ok.dll";
        const auto no_handshake_fixture = fixtures / L"voc_loader_fixture_no_handshake.dll";
        const auto reject_fixture = fixtures / L"voc_loader_fixture_reject.dll";
        require(std::filesystem::is_regular_file(ok_fixture), "fixture DLL missing: voc_loader_fixture_ok.dll");
        require(std::filesystem::is_regular_file(no_handshake_fixture),
                "fixture DLL missing: voc_loader_fixture_no_handshake.dll");
        require(std::filesystem::is_regular_file(reject_fixture), "fixture DLL missing: voc_loader_fixture_reject.dll");
        [[maybe_unused]] EnvironmentIsolation isolation;
        TempDirectory temp;
        check_disabled(ok_fixture);
        check_unknown_backend();
        check_invalid_candidate();
        check_module_load_failed(temp.path());
        check_missing_handshake(no_handshake_fixture);
        check_capability_rejected(reject_fixture);
        check_open_success_clears_diagnostic(temp.path(), ok_fixture);
        check_entry_open_failures(reject_fixture, no_handshake_fixture);
        check_entry_recovery_and_single_open(temp.path(), ok_fixture);
        check_entry_missing_export(ok_fixture);
        check_thread_isolation(temp.path(), ok_fixture);
        std::println("backend.loader checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.loader failed: {}", error.what());
        return 1;
    }
}
