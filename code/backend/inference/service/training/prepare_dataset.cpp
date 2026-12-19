module voc.training.service;
import std;
import gsv.training.annotation;
import gsv.training.dataset;
import voc.training.synthesis.gsv.dataset_gpu;
import voc.inference.service.runtime;

extern "C++" {
namespace voc {
namespace {
struct DatasetGpuAbi {
    using Function = decltype(&gsv_prepare_dataset_gpu);
    static constexpr auto backend = VOC_INFERENCE_GSV;
    static constexpr auto name = "gsv_prepare_dataset_gpu";
};
}

bool edit_gsv_annotations(const gsv::train::AnnotationOptions& options, const gsv::train::AnnotationView& view) {
    return gsv::train::edit_annotations(options, view);
}

gsv::train::PrepareDatasetResult prepare_gsv_dataset(const gsv::train::PrepareDatasetOptions &options,
    std::stop_token stop, const std::function<void(const gsv::train::DatasetProgress &)> &progress) {
    if (stop.stop_requested()) return {.cancelled = true};
    const auto devices = gsv::train::dataset_device_names(options);
    if (std::ranges::all_of(devices, [](const auto &device) { return device == "cpu"; }))
        return gsv::train::run_prepare_dataset(options, stop, progress);

    const auto run = gpu::entry<DatasetGpuAbi>();
    if (!run) throw std::runtime_error("无法加载支持 CUDA 训练数据准备的 voc_torch_gpu.dll：" +
        voc::inference::describe(gpu::last_load_diagnostic()));
    const GsvDatasetRequest request{
        options.input.c_str(), options.output.c_str(), options.audio_root.c_str(), options.models.c_str(),
        options.data.c_str(), options.device.c_str(), options.shard_devices.c_str(),
        options.n_process, options.reuse_existing, options.cuda_half};
    struct Context {
        std::stop_token stop;
        const std::function<void(const gsv::train::DatasetProgress &)> &progress;
        std::exception_ptr callback_error;
    } context{stop, progress, {}};
    const auto report = [](void *user, std::size_t finished, std::size_t total, std::size_t line,
                           const char *file, const char *error) -> int {
        auto &ctx = *static_cast<Context *>(user);
        try {
            if (ctx.progress) ctx.progress({finished, total, line, file, error});
            return 0;
        } catch (...) {
            ctx.callback_error = std::current_exception();
            return -1;
        }
    };
    const auto cancelled = [](void *user) -> int { return static_cast<Context *>(user)->stop.stop_requested(); };
    char error[1024]{};
    GsvDatasetResult result{};
    const int rc = run(&request, &result, &context, report, cancelled, error, sizeof(error));
    if (context.callback_error) std::rethrow_exception(context.callback_error);
    if (rc < 0) throw std::runtime_error(error);
    return {.succeeded = result.succeeded, .failed = result.failed,
            .output = rc == 1 ? std::filesystem::path{} : options.output, .cancelled = rc == 1,
            .reused = result.reused != 0};
}
}

} // extern "C++"