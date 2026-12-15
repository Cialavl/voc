export module voc.inference.service.rvc.gpu_abi;
import std;

export extern "C++" {

// RVC GPU 运行时模块 C ABI（voc_torch_gpu.dll）—— 接口版本 2（R01）。
//
// 版本协商与布局校验约定（宿主 rvc_runner.cpp / realtime_host.cpp 与插件 gpu_abi/*.cpp
// 必须共同遵守；任何字段增删/重排都必须同时提升 VOC_RVC_GPU_API_VERSION）：
//   1. 所有跨 DLL 的版本化结构体，前两个字段固定为
//        std::uint32_t struct_size;   // 调用方填 sizeof(本端结构)
//        std::uint32_t api_version;   // 调用方填 VOC_RVC_GPU_API_VERSION
//   2. 插件必须导出 voc_rvc_gpu_api_version(host_version)：仅当 host_version 等于自身
//      支持的 VOC_RVC_GPU_API_VERSION 时返回自身版本，否则返回 0 拒绝协商。
//   3. 宿主先加载模块并做版本协商，再绑定带 _v2 后缀的入口；缺少版本导出、版本不等、
//      缺少 _v2 导出都在调用转换/打开设备之前返回“接口版本不兼容/必须与主程序同版本重建”。
//   4. 插件入口第一步校验 api_version 必须相等、struct_size 不得小于插件本端已知结构大小
//      （允许未来同版本只在尾部追加字段，插件只读取自己已知的前缀）；实时入口还要校验
//      显式传入的 config_size 不得小于本端结构大小。校验失败时不触碰其余字段、不转换、不打开设备。
//   5. 旧导出 voc_rvc_gpu_convert / voc_rvc_realtime_start 已删除：旧宿主加载新插件在绑定
//      阶段即 MissingExport；新宿主加载旧插件因缺少版本/_v2 导出在调用前失败。
// 结构布局校验与请求字段映射的纯规则见 compute/rvc/contracts/service_rules.ixx。

inline constexpr std::uint32_t VOC_RVC_GPU_API_VERSION = 2u;

// 版本协商函数：参数为宿主版本，返回插件自身 VOC_RVC_GPU_API_VERSION（不匹配时返回 0）。
typedef std::uint32_t (*VocRvcGpuApiVersionFn)(std::uint32_t host_version);

// v2 离线转换请求：完整对应 voc::RvcOptions（单文件与批量），由宿主逐字段组装。
// 前两个字段为版本化头部；其后原有单文件字段的语义与原 VocRvcGpuOptions 相同；
// 再往后是 v2 补齐的复现参数与批量请求字段。字符串均为 UTF-8，允许空串；指针仅在调用期间有效。
struct VocRvcGpuOptionsV2 {
    std::uint32_t struct_size;
    std::uint32_t api_version;
    // —— 原有单文件字段（语义不变）——
    const char* input_wav;      // 单文件输入；批量时为目录（多选时可为空）
    const char* output_wav;     // 单文件输出
    const char* rvc_root;
    const char* model_path;
    const char* index_path;
    int pitch;
    float index_rate;
    float protect;
    float rms_mix;
    int resample_sr;
    int sid;
    const char* f0_method;
    int output_format;
    int bitrate_kbps;
    int use_cuda;
    int automatic_device;
    int use_directml;
    int device_index;
    const char* fp16_mode;
    // —— v2 补齐：复现参数（字段名/单位/默认值与 voc::RvcOptions 一致）——
    int use_fp16;               // 旧语义开关（1 = 等价 fp16_mode="on"）
    int x_pad;                  // 显式切段覆盖；< 1 = 使用设备档默认
    int x_query;
    int x_center;
    int x_max;
    std::int64_t seed;          // < 0 = 不固定随机种子
    // —— v2 补齐：批量请求 ——
    int batch;                  // 1 = 强制批量模式
    int recursive;              // 1 = 递归子目录
    int overwrite;              // 1 = 覆盖已存在产物
    const char* output_dir;     // 批量输出目录
    const char* const* input_files;   // 多选输入文件列表（UTF-8）
    std::size_t input_file_count;
};

typedef void (*VocRvcGpuLogFn)(void* user, const char* text, int level);
typedef void (*VocRvcGpuProgressFn)(void* user, float fraction, const char* stage);
typedef int (*VocRvcGpuCancelFn)(void* user);

// 逐项结果回调（R04）：单文件回调 1 项；批量按处理顺序每项回调一次（含跳过项）。
//   status：0 = 成功，1 = 跳过（输出已存在且未覆盖），2 = 失败；
//   output：最终输出路径（失败项为尝试写入的计划输出）；
//   error ：失败原因（status=2 时非空），其余为空串。
typedef void (*VocRvcGpuItemFn)(void* user, std::size_t index, const char* input, const char* output,
    int status, const char* error);

// 批量汇总（R04）：单文件时 batch=0，total/ok 与 RvcOutcome 单文件计数一致（成功 total=1,ok=1；
// 失败时均为 0）；批量时 total/ok/skipped/failed/cancelled 完整对应 RvcOutcome 的 batch_* 与 cancelled。
struct VocRvcGpuBatchSummary {
    int batch;
    int total;
    int ok;
    int skipped;
    int failed;
    int cancelled;
};

// 同步转换 v2（R01/R04）：完整请求（单文件或批量）交给同一个 RvcConversionSession::run 执行，
// 逐项结果经 item_fn 回放、汇总经 summary 回传。
// 返回 1 = 整体成功（单文件成功，或批量无失败且未取消）；0 = 失败/部分失败/取消。
// error/out_path/audio_seconds/elapsed_seconds/device 语义保持：失败/部分失败/取消时 device 必为空串；
// （批量全部跳过属于整体成功，但无实际执行，device 同样为空串）
// 批量部分失败时 out_path 为首个成功产物、audio_seconds 为成功项时长之和。
typedef int (*VocRvcGpuConvertV2Fn)(const VocRvcGpuOptionsV2* options, void* user,
    VocRvcGpuLogFn log_fn, VocRvcGpuProgressFn progress_fn, VocRvcGpuCancelFn cancel_fn,
    VocRvcGpuItemFn item_fn,
    char* error, int error_size, char* out_path, int out_path_size,
    float* audio_seconds, double* elapsed_seconds, char* device, int device_size,
    VocRvcGpuBatchSummary* summary);

struct VocRvcSeparationOptions {
    const wchar_t *input, *primary, *secondary, *models, *weights, *config;
    const char* preset_id;
    const wchar_t* const* inputs;
    std::size_t input_count;
    int device_index, format, bitrate;
};

struct VocRvcSeparationResult {
    std::size_t total, completed, failed;
    int cancelled;
};

using VocRvcSeparationProgressFn = int (*)(void*, std::size_t, std::size_t, const char*, int, float);
// Register a stop handler for the synchronous call. Passing null unregisters it
// and waits for any active invocation before its context is destroyed.
using VocRvcSeparationStopFn = void (*)(void*);
using VocRvcSeparationBindStopFn = void (*)(void*, VocRvcSeparationStopFn, void*);
using VocRvcGpuSeparateFn = int (*)(const VocRvcSeparationOptions*, VocRvcSeparationResult*, void*,
    VocRvcSeparationProgressFn, VocRvcSeparationBindStopFn, char*, int);

// RVC 实时变声 GPU 运行时模块 C ABI（voc_torch_gpu.dll）
// 主程序 CPU 静态；实时页选择 CUDA/自动时动态加载本模块（模块内含实时引擎 + WASAPI/PortAudio 设备宿主）。
// 显式 CUDA（use_cuda=1, automatic_device=0）缺失/启动失败由主程序报错；只有自动设备
// （automatic_device=1）才允许回退内置实时宿主。
// 版本 2：配置头部前两字段为 struct_size/api_version；启动入口改名为 voc_rvc_realtime_start_v2
// 并显式传入 config_size；其余实时函数（create/destroy/stop/busy/update/stats）布局未变，保留原名。

struct VocRvcRealtimeConfigC {
    std::uint32_t struct_size;
    std::uint32_t api_version;
    const char* rvc_root;
    const char* model_path;
    const char* index_path;
    const char* input_device;
    const char* output_device;
    const char* host_api;
    int wasapi_exclusive;
    int use_model_sample_rate;
    int pitch;
    float formant;
    float index_rate;
    float rms_mix;
    float threshold;
    int f0_method;
    double block_ms;
    double crossfade_ms;
    double extra_ms;
    int input_denoise;
    int output_denoise;
    int mode;
    int use_cuda;
    int automatic_device;   // 1 = Auto（允许 GPU→CPU 回退）；0 = 按 use_cuda 解释为显式 CUDA 或 CPU
    int use_directml_features;
    int device_index;
    const char* fp16_mode;
    int use_cuda_graphs;
    const char* capture_wet;
    const char* capture_dry;
};

struct VocRvcRealtimeLiveC {
    int pitch;
    float formant;
    float index_rate;
    float rms_mix;
    float threshold;
    int f0_method;
    int input_denoise;
    int output_denoise;
    int mode;
};

struct VocRvcRealtimeStatsC {
    int loading;
    int ready;
    int failed;
    char status[256];
    char error[512];
    char input_device[256];
    char output_device[256];
    char device_label[256];
    char f0_name[32];
    char mode_name[64];
    char index_path[1024];
    int sample_rate;
    int block_frames;
    int buffer_frames;
    int capture_bytes;
    int render_bytes;
    int exclusive;
    int cuda;
    int fp16;
    int cuda_graphs;
    std::uint64_t captured_blocks;
    std::uint64_t processed_blocks;
    std::uint64_t rendered_blocks;
    std::uint64_t dropped_blocks;
    std::uint64_t underrun_blocks;
    double last_infer_ms;
    double avg_infer_ms;
    double max_infer_ms;
    double output_latency_ms;
    double algo_latency_ms;
    double elapsed_seconds;
};

typedef void* (*VocRvcRealtimeCreateFn)();
typedef void (*VocRvcRealtimeDestroyFn)(void* handle);
// 版本 2 启动入口（导出名 voc_rvc_realtime_start_v2）：config_size 为 config 所指结构的字节数。
typedef int (*VocRvcRealtimeStartFn)(void* handle, const VocRvcRealtimeConfigC* config, int config_size,
    char* error, int error_size);
typedef void (*VocRvcRealtimeStopFn)(void* handle);
typedef int (*VocRvcRealtimeBusyFn)(void* handle);
typedef void (*VocRvcRealtimeUpdateFn)(void* handle, const VocRvcRealtimeLiveC* live);
typedef void (*VocRvcRealtimeStatsFn)(void* handle, VocRvcRealtimeStatsC* stats);

}
