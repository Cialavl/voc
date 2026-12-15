export module voc.foundation.gpu_adapter;
import std;

export namespace voc::gpu {
/// Human-readable DXGI adapter name for diagnostics; returns empty on an invalid index or query failure.
std::string adapter_name(int index);

/// CUDA driver free/total VRAM snapshot for diagnostics. ok=false when GPU modules
/// are disabled (VOC_DISABLE_GPU_MODULE) or the driver cannot be queried.
struct MemoryInfo {
    bool ok{};
    std::uint64_t free_bytes{};
    std::uint64_t total_bytes{};
};
MemoryInfo query_gpu_memory();
}
