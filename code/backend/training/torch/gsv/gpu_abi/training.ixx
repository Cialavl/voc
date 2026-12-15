export module voc.training.synthesis.gsv.gpu_abi;
import std;

export extern "C++" {
// GPU training ABI passed between voc.exe and voc_torch_gpu.dll.
// 路径字段一律 UTF-8：插件接收端必须显式按 UTF-8 解码（Windows 上
// std::filesystem::path(std::string) 按 ANSI 代码页解释），见 gsv.training.job 的
// training_path_from_utf8 / training_path_to_utf8。
// kind: 0=S1 GPT, 1=S2 LoRA, 2=S2 全参
// version: 0=v5turbo, 1=v5dev
// amp: 0=auto, 1=on, 2=off
struct GsvTrainRequest {
    const char* dataset;
    const char* frontend;
    const char* train_models;
    const char* sovits_base;
    const char* output;
    const char* resume_from;
    const char* devices;
    int kind;
    int version;
    int epochs;
    int batch;
    int save_every;
    int lora_rank;
    int max_steps;
    int cuda;
    int amp;
    int resume;
    int keep_latest;
    int save_weights;
    int grad_checkpointing;
    int dpo;
};

typedef void (*GsvTrainLogFn)(void* user, int level, const char* utf8_message);
// stage 与 gsv::train::TrainingStage 一致：0=Features 1=Loading 2=Batch 3=Saving 4=Published
typedef void (*GsvTrainProgressFn)(void* user, int stage, int epoch, int epochs,
                                   std::int64_t global_step, int batch, int batches, double loss);
typedef int (*GsvTrainCancelledFn)(void* user);

inline constexpr int GSV_TRAIN_API_VERSION = 2;

// v2 进度事件：在 v1 数值字段之外携带本次发布事件的检查点/权重路径（UTF-8）。
// 宿主用这些路径展示/校验产物，不再按文件命名规则猜检查点或读 train_report.txt。
// stage 与 gsv::train::TrainingStage 一致：0=Features 1=Loading 2=Batch 3=Saving 4=Published
struct GsvTrainProgressV2 {
    int stage;
    int epoch;
    int epochs;
    std::int64_t global_step;
    int batch;
    int batches;
    double loss;
    const char* checkpoint;   // stage==4 且本次发布了检查点时的 UTF-8 路径，可为空
    const char* weights;      // stage==4 且本次发布了推理权重时的 UTF-8 路径，可为空
    // R07：有效/跳过/待累积参数更新计数（后端尚未统计时为 0，宿主按 0 显示未知）。
    std::int64_t effective_updates;
    std::int64_t skipped_updates;
    std::int64_t pending_gradients;
};
typedef void (*GsvTrainProgressV2Fn)(void* user, const GsvTrainProgressV2* update);

// v2 结果出参：区分“已请求取消 / 已停止 / 已完成提交”，并回传实际执行设备。
// stop 与完成可能在同一调用内竞争：stopped 表示训练在可中断点停下且未提交最终产物；
// completed 表示以完成状态返回（即使此前收到过取消请求）；published 表示停止/完成前
// 至少发布过一次检查点或权重（诊断/断点产物保留）。
// 宿主必须先把 struct_size 与 api_version 填成 sizeof(结构) 与 GSV_TRAIN_API_VERSION，插件在调用入口
// 校验，布局不一致时在触碰其它字段前返回明确错误（必须与主程序同版本重建）。
struct GsvTrainRunOutcome {
    std::int32_t struct_size;       // = sizeof(GsvTrainRunOutcome)，宿主校验布局
    std::int32_t api_version;       // = GSV_TRAIN_API_VERSION
    std::int32_t cancel_requested;  // 运行期间宿主取消回调命中过
    std::int32_t stopped;           // 在可中断点停止（未提交最终产物）
    std::int32_t completed;         // 以完成状态返回
    std::int32_t published;         // 发布过检查点/权重
    std::int32_t device_index;      // 实际执行设备编号；-1 表示未知/CPU
    char device[32];                // 实际执行设备标识（UTF-8，如 cuda:0 / cpu）
};

extern "C" int gsv_train_api_version();
extern "C" int gsv_train_available();
extern "C" int gsv_train_run(const GsvTrainRequest* request,
                                   GsvTrainLogFn log_fn, GsvTrainProgressFn progress_fn,
                                   GsvTrainCancelledFn cancelled_fn, void* user,
                                   char* error, int error_size);
// v2 入口：与 v1 返回值语义一致（0 成功 / 1 取消 / 负数失败），另经 outcome 回传
// 发布路径计数、取消/停止/完成状态与实际设备。宿主按 gsv_train_api_version 选择入口。
extern "C" int gsv_train_run_v2(const GsvTrainRequest* request,
                                GsvTrainLogFn log_fn, GsvTrainProgressV2Fn progress_fn,
                                GsvTrainCancelledFn cancelled_fn, void* user,
                                GsvTrainRunOutcome* outcome,
                                char* error, int error_size);
}
