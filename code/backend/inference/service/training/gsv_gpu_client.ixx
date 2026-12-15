export module voc.training.gsv.gpu_client;
import std;
import gsv.training.job;
import voc.training.synthesis.gsv.gpu_abi;

export namespace voc::training {

// R13：训练设备查询把“插件入口 / 版本/握手 / 必需导出 / 可用 CUDA 设备”分层，
// 不再只返回一个“入口或设备不可用”。现有 gpu_training_available() 基于本结构实现。
struct GsvTrainingDeviceStatus {
    gsv::train::TrainingGpuDeviceState state = gsv::train::TrainingGpuDeviceState::PluginMissing;
    bool plugin_present = false;
    bool api_version_ok = false;
    bool exports_ok = false;
    bool cuda_available = false;
    int api_version = 0;
    // v2 插件在进度事件里回传发布产物路径；v1 旧插件没有路径，宿主按旧规则兜底。
    bool supports_published_paths = false;
    std::string module_path;
    std::string detail;   // 面向用户的具体原因（缺插件/版本不符/缺导出/无设备）
};

GsvTrainingDeviceStatus query_gpu_training_devices(const std::string& hint_dir = {});

bool gpu_training_available(const std::string& hint_dir = {});

// 进度事件（宿主侧）：v2 插件带 UTF-8 发布路径，v1 旧插件路径为空。
struct GsvTrainingProgress {
    int stage = 0;
    int epoch = 0;
    int epochs = 0;
    int batch = 0;
    int batches = 0;
    std::int64_t global_step = 0;
    double loss = 0;
    std::string checkpoint;   // 本次发布事件的检查点路径（UTF-8）
    std::string weights;      // 本次发布事件的推理权重路径（UTF-8）
    // R07：有效/跳过/待累积参数更新计数（旧插件/未统计时为 0）。
    std::int64_t effective_updates = 0;
    std::int64_t skipped_updates = 0;
    std::int64_t pending_gradients = 0;
};
using GsvTrainingProgressFn = std::function<void(const GsvTrainingProgress&)>;

// 运行结果：区分已请求取消/已停止/已完成提交，并保存插件回传的实际设备与发布产物。
struct GsvTrainingOutcome {
    int rc = 0;
    bool cancel_requested = false;
    bool stopped = false;
    bool completed = false;
    bool published = false;
    bool published_paths_supported = false;
    int device_index = -1;
    std::string device;      // 实际执行设备标识（如 cuda:0 / cuda / cpu）
    std::string checkpoint;  // 最近一次发布的检查点（UTF-8，v2 才有）
    std::string weights;     // 最近一次发布的推理权重（UTF-8，v2 才有）
    std::string error;
};

GsvTrainingOutcome run_gpu_training(const GsvTrainRequest& request, GsvTrainLogFn log,
                                    const GsvTrainingProgressFn& progress,
                                    GsvTrainCancelledFn cancelled, void* user);

}
