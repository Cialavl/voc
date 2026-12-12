export module voc.training.synthesis.gsv.gpu_abi;
import std;

export extern "C++" {
// GPU training ABI passed between voc.exe and voc_torch_gpu.dll.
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

extern "C" int gsv_train_api_version();
extern "C" int gsv_train_available();
extern "C" int gsv_train_run(const GsvTrainRequest* request,
                                   GsvTrainLogFn log_fn, GsvTrainProgressFn progress_fn,
                                   GsvTrainCancelledFn cancelled_fn, void* user,
                                   char* error, int error_size);
}
