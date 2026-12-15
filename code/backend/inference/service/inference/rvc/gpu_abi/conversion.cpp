module;

#include <cstring>
#include "../rvc_item_events.h"

module voc.inference.service.rvc.gpu_abi;
import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.rules;

extern "C++" {
namespace {

void copy_text(char* dst, int size, const std::string& text) {
    if (dst == nullptr || size <= 0) return;
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(size - 1), text.size());
    std::memcpy(dst, text.data(), n);
    dst[n] = '\0';
}

struct ItemTarget {
    VocRvcGpuItemFn fn = nullptr;
    void* user = nullptr;
};

// 会话层逐项事件 → C ABI item_fn（指针只在同步回调期间有效，立即复制为 C 字符串）。
void forward_item(void* context, const voc::RvcItemEvent& event) {
    auto* target = static_cast<ItemTarget*>(context);
    target->fn(target->user, event.index, event.input == nullptr ? "" : event.input->c_str(),
               event.output == nullptr ? "" : event.output->c_str(), event.status,
               event.error == nullptr ? "" : event.error->c_str());
}

} // namespace

// R01 版本协商导出：voc_torch_gpu.dll 的 RVC 离线/实时入口共享同一接口版本。
// 仅当宿主版本等于自身支持版本时返回自身 VOC_RVC_GPU_API_VERSION，否则返回 0 拒绝。
extern "C" __declspec(dllexport) std::uint32_t voc_rvc_gpu_api_version(std::uint32_t host_version) {
    return host_version == VOC_RVC_GPU_API_VERSION ? VOC_RVC_GPU_API_VERSION : 0u;
}

// R01/R04 离线转换 v2：完整请求（单文件或批量）→ 同一个 RvcConversionSession::run；
// 逐项 item_fn 由会话层观察者无损回放（含跳过项），汇总经 summary 回传。
extern "C" __declspec(dllexport) int voc_rvc_gpu_convert_v2(const VocRvcGpuOptionsV2* options, void* user,
    VocRvcGpuLogFn log_fn, VocRvcGpuProgressFn progress_fn, VocRvcGpuCancelFn cancel_fn, VocRvcGpuItemFn item_fn,
    char* error, int error_size, char* out_path, int out_path_size,
    float* audio_seconds, double* elapsed_seconds, char* device, int device_size,
    VocRvcGpuBatchSummary* summary) {
    // 第一步：只校验版本化头部/空指针/请求完整性；不匹配时在触碰其他字段、转换或打开设备之前返回。
    if (auto valid = voc::validate_rvc_gpu_convert_request(options, VOC_RVC_GPU_API_VERSION); !valid) {
        copy_text(device, device_size, "");
        copy_text(error, error_size, valid.error());
        if (summary != nullptr) *summary = VocRvcGpuBatchSummary{};
        return 0;
    }
    voc::RvcOptions request = voc::rvc_options_from_gpu_request(*options);
    ItemTarget target{item_fn, user};
    voc::RvcItemObserverGuard observer_guard(item_fn != nullptr ? &forward_item : nullptr, &target);
    voc::RvcConversionSession session;
    const auto outcome = session.run(std::move(request), {
        .log = [&](const std::string& text, int level) {
            if (log_fn) log_fn(user, text.c_str(), level);
        },
        .progress = [&](float fraction, const std::string& stage) {
            if (progress_fn) progress_fn(user, fraction, stage.c_str());
        },
        .cancelled = [&] { return cancel_fn && cancel_fn(user) != 0; },
    });
    if (audio_seconds) *audio_seconds = outcome.audio_seconds;
    if (elapsed_seconds) *elapsed_seconds = outcome.elapsed_seconds;
    copy_text(out_path, out_path_size, outcome.out_path);
    // 语义保持：仅整体成功（返回 1）时回传实际执行设备；失败/部分失败/取消时 device 一律为空串，
    // 不携带旧缓存设备或已完成项的设备（批量全部跳过时 outcome.ok=true 但 device 本身为空）。
    copy_text(device, device_size, outcome.ok ? outcome.device : std::string());
    if (summary != nullptr) {
        *summary = VocRvcGpuBatchSummary{};
        summary->batch = outcome.batch ? 1 : 0;
        summary->total = outcome.batch_total;
        summary->ok = outcome.batch_ok;
        summary->skipped = outcome.batch_skipped;
        summary->failed = outcome.batch_failed;
        summary->cancelled = outcome.cancelled ? 1 : 0;
    }
    if (!outcome.ok) copy_text(error, error_size, outcome.cancelled ? "已取消" : outcome.error);
    return outcome.ok ? 1 : 0;
}
} // extern "C++"
