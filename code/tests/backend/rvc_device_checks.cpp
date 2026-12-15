import std;
import voc.inference.service.rvc;

namespace {

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void check_realtime_device_policy() {
    using voc::audio::RvcRealtimeDevicePolicy;
    using voc::audio::resolve_realtime_device_policy;

    // CPU: legacy defaults and explicit CPU both stay CPU and never try the GPU plugin.
    const auto legacy_cpu = resolve_realtime_device_policy(false, false);
    require(legacy_cpu == RvcRealtimeDevicePolicy::Cpu, "default legacy fields must resolve to CPU");
    require(!voc::audio::rvc_realtime_policy_uses_gpu_plugin(legacy_cpu), "CPU must not try the GPU plugin");
    require(!voc::audio::rvc_realtime_policy_requires_cuda(legacy_cpu), "CPU must not require CUDA");
    require(!voc::audio::rvc_realtime_policy_allows_cpu_fallback(legacy_cpu), "CPU is not a CUDA fallback");

    // DirectML features is the existing CPU-main-network + DirectML-feature path; it is not an
    // automatic CUDA fallback and must not start the realtime GPU plugin.
    const auto directml_features = resolve_realtime_device_policy(false, false, true);
    require(directml_features == RvcRealtimeDevicePolicy::Cpu,
            "legacy DirectML feature request must keep the CPU policy");
    require(!voc::audio::rvc_realtime_policy_uses_gpu_plugin(directml_features),
            "DirectML feature path must not load the realtime GPU plugin");

    // Explicit CUDA: use_cuda=true, automatic_device=false -> must use CUDA or fail.
    const auto explicit_cuda = resolve_realtime_device_policy(true, false);
    require(explicit_cuda == RvcRealtimeDevicePolicy::Cuda,
            "use_cuda=true with automatic_device=false must resolve to explicit CUDA");
    require(voc::audio::rvc_realtime_policy_uses_gpu_plugin(explicit_cuda),
            "explicit CUDA must try the GPU plugin first");
    require(voc::audio::rvc_realtime_policy_requires_cuda(explicit_cuda),
            "explicit CUDA must require a real CUDA execution path");
    require(!voc::audio::rvc_realtime_policy_allows_cpu_fallback(explicit_cuda),
            "explicit CUDA must never fall back to CPU");
    require(resolve_realtime_device_policy(true, false, true) == RvcRealtimeDevicePolicy::Cuda,
            "a stray DirectML feature flag must not downgrade explicit CUDA");

    // Auto: automatic_device=true allows GPU plugin -> built-in CUDA -> CPU fallback.
    const auto automatic = resolve_realtime_device_policy(false, true);
    require(automatic == RvcRealtimeDevicePolicy::Auto,
            "automatic_device=true with use_cuda=false must resolve to Auto");
    require(voc::audio::rvc_realtime_policy_uses_gpu_plugin(automatic),
            "Auto should try the GPU plugin");
    require(!voc::audio::rvc_realtime_policy_requires_cuda(automatic),
            "Auto must not require CUDA");
    require(voc::audio::rvc_realtime_policy_allows_cpu_fallback(automatic),
            "only Auto may fall back to CPU");

    // Compatibility: legacy callers that set both booleans mean Auto, not explicit CUDA.
    const auto legacy_auto = resolve_realtime_device_policy(true, true);
    require(legacy_auto == RvcRealtimeDevicePolicy::Auto,
            "use_cuda=true with automatic_device=true must resolve to Auto");
    require(voc::audio::rvc_realtime_policy_allows_cpu_fallback(legacy_auto),
            "automatic_device must take precedence over the legacy use_cuda bool");

    // Struct defaults must stay CPU so existing aggregate/default construction is unchanged.
    const voc::audio::RealtimeHostConfig defaults;
    require(resolve_realtime_device_policy(defaults.use_cuda, defaults.automatic_device,
                                           defaults.use_directml_features) == RvcRealtimeDevicePolicy::Cpu,
            "RealtimeHostConfig defaults must resolve to CPU");
}

void check_execution_device_tokens() {
    using namespace voc;
    require(RvcExecutionDevice{}.token() == "cpu", "default execution device must be cpu");
    require(RvcExecutionDevice{RvcExecutionBackend::Cpu, 9}.token() == "cpu",
            "CPU token must not include an index");
    require(RvcExecutionDevice{RvcExecutionBackend::Cuda, 0}.token() == "cuda:0", "cuda:0 token wrong");
    require(RvcExecutionDevice{RvcExecutionBackend::Cuda, 7}.token() == "cuda:7", "cuda:N token wrong");
    require(RvcExecutionDevice{RvcExecutionBackend::DirectMl, 0}.token() == "directml:0",
            "directml:0 token wrong");
    require(RvcExecutionDevice{RvcExecutionBackend::DirectMl, 3}.token() == "directml:3",
            "directml:N token wrong");

    const auto cuda = parse_rvc_execution_device("cuda:2");
    require(cuda.has_value() && cuda->backend == RvcExecutionBackend::Cuda && cuda->index == 2,
            "cuda:2 did not parse as CUDA index 2");
    require(cuda->token() == "cuda:2", "parsed CUDA token did not round-trip");
    const auto directml = parse_rvc_execution_device("directml:5");
    require(directml.has_value() && directml->backend == RvcExecutionBackend::DirectMl &&
                directml->index == 5,
            "directml:5 did not parse as DirectML index 5");
    require(directml->token() == "directml:5", "parsed DirectML token did not round-trip");
    const auto cpu = parse_rvc_execution_device("cpu");
    require(cpu.has_value() && cpu->backend == RvcExecutionBackend::Cpu && cpu->index == 0,
            "cpu did not parse as CPU");
    require(cpu->token() == "cpu", "parsed CPU token did not round-trip");
    const auto normalized = parse_rvc_execution_device("cuda:02");
    require(normalized.has_value() && normalized->index == 2 && normalized->token() == "cuda:2",
            "leading-zero device index was not normalized");

    const std::string_view invalid_tokens[] = {
        "", "cpu:0", "CPU", " cpu", "cpu ", "cuda", "cuda:", "cuda:-1", "cuda:+1",
        "cuda:x", "cuda:1x", "cuda:1.0", "cuda:plugin", "cuda:0 ", "cuda: 0",
        "cuda:9999999999", "directml", "directml:", "directml:-2", "dml:0", "gpu:0", "plugin"};
    for (const std::string_view token : invalid_tokens) {
        require(!parse_rvc_execution_device(token).has_value(),
                "invalid actual-device token was accepted: '" + std::string(token) + "'");
    }
}

void check_outcome_device_rules() {
    using namespace voc;
    const RvcExecutionDevice cpu{RvcExecutionBackend::Cpu, 0};
    const RvcExecutionDevice cuda1{RvcExecutionBackend::Cuda, 1};
    const RvcExecutionDevice directml0{RvcExecutionBackend::DirectMl, 0};

    require(RvcOutcome{}.device.empty(), "default RvcOutcome must not carry a device");
    require(rvc_should_report_actual_device(true, false, 0), "successful single run must report device");
    require(!rvc_should_report_actual_device(false, false, 0), "failed single run must not report device");
    require(!rvc_should_report_actual_device(false, false, 1),
            "failed single run must ignore any batch counter");
    require(!rvc_should_report_actual_device(true, true, 0),
            "batch with zero completed files (all skipped) must not report device");
    require(!rvc_should_report_actual_device(false, true, 0),
            "batch with zero completed files (all failed) must not report device");
    require(rvc_should_report_actual_device(false, true, 2),
            "batch partial success must report device because files were really completed");
    require(rvc_should_report_actual_device(true, true, 3), "successful batch must report device");

    require(rvc_outcome_device_token(true, false, 0, true, cuda1) == "cuda:1",
            "successful single CUDA run must report cuda:1");
    require(rvc_outcome_device_token(false, true, 2, true, directml0) == "directml:0",
            "partial batch on DirectML must report directml:0");
    require(rvc_outcome_device_token(false, true, 1, true, cpu) == "cpu",
            "cancelled batch with one completed file must report its actual CPU device");
    require(rvc_outcome_device_token(true, false, 0, true, cpu) == "cpu",
            "successful CPU run must report cpu");

    // Old cached device must never leak into a failed/cancelled/skipped result.
    require(rvc_outcome_device_token(false, false, 0, true, cuda1).empty(),
            "failed single run reused a cached cuda device");
    require(rvc_outcome_device_token(false, false, 0, true, cpu).empty(),
            "failed single run reused a cached cpu device");
    require(rvc_outcome_device_token(true, true, 0, true, directml0).empty(),
            "all-skipped batch reused a cached directml device");
    require(rvc_outcome_device_token(false, true, 0, true, cuda1).empty(),
            "all-failed batch reused a cached cuda device");
    require(rvc_outcome_device_token(true, false, 0, false, cuda1).empty(),
            "success without a known actual device invented a device token");
    require(rvc_outcome_device_token(false, true, 3, false, cpu).empty(),
            "batch without a known actual device invented a device token");
}

void check_plugin_device_result_conversion() {
    using namespace voc;
    const auto cpu = rvc_plugin_device_result(true, "cpu");
    require(cpu.accepted && cpu.device == "cpu" && cpu.error.empty(),
            "plugin success with cpu must be accepted as cpu");
    const auto cuda = rvc_plugin_device_result(true, "cuda:2");
    require(cuda.accepted && cuda.device == "cuda:2" && cuda.error.empty(),
            "plugin success with cuda:2 must be accepted as cuda:2");
    const auto directml = rvc_plugin_device_result(true, "directml:3");
    require(directml.accepted && directml.device == "directml:3" && directml.error.empty(),
            "plugin success with directml:3 must be accepted as directml:3");
    const auto normalized = rvc_plugin_device_result(true, "cuda:02");
    require(normalized.accepted && normalized.device == "cuda:2",
            "plugin device index was not normalized");

    // A plugin failure is a failure even if the output buffer still holds an old device string.
    const auto failed_with_stale = rvc_plugin_device_result(false, "cuda:0");
    require(!failed_with_stale.accepted && failed_with_stale.device.empty() &&
                failed_with_stale.error.empty(),
            "plugin failure must not expose a stale reported device");

    // A successful batch whose files were all skipped has no actual execution. The plugin reports
    // success with an empty device; the host must accept it without inventing cuda:plugin or a
    // fallback device. (Ordinary single/batch work always reports a real device, see outcome rules.)
    const auto missing = rvc_plugin_device_result(true, "");
    require(missing.accepted && missing.device.empty() && missing.error.empty(),
            "plugin success without completed work must stay success with an empty device");
    require(!rvc_plugin_device_result(false, "").accepted,
            "plugin failure with an empty device must still be a failure");
    const auto legacy_sentinel = rvc_plugin_device_result(true, "cuda:plugin");
    require(!legacy_sentinel.accepted && legacy_sentinel.device.empty() &&
                legacy_sentinel.error.contains("cuda:plugin"),
            "legacy cuda:plugin sentinel must not be accepted as an actual device");
    const auto unknown_backend = rvc_plugin_device_result(true, "dml:0");
    require(!unknown_backend.accepted && unknown_backend.device.empty() &&
                unknown_backend.error.contains("dml:0"),
            "unknown plugin device format must be rejected without guessing");

    const std::string_view invalid_reports[] = {"cuda", "cuda:", "cuda:-1", "cuda:x",
                                               "directml:", "directml:-3", " CPU", "gpu:0"};
    for (const std::string_view report : invalid_reports) {
        const auto result = rvc_plugin_device_result(true, report);
        require(!result.accepted && result.device.empty() && !result.error.empty(),
                "invalid plugin device report was accepted: '" + std::string(report) + "'");
    }
}

} // namespace

int main() {
    try {
        check_realtime_device_policy();
        check_execution_device_tokens();
        check_outcome_device_rules();
        check_plugin_device_result_conversion();
        std::println("backend.rvc_device checks passed: realtime policy, device tokens, outcome rules, plugin result conversion");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.rvc_device failed: {}", error.what());
        return 1;
    }
}
