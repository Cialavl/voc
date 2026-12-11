module voc.training.synthesis.gsv.dataset_gpu;
import std;
import gsv.training.api;

extern "C" int gsv_prepare_dataset_gpu(const GsvDatasetRequest *request, GsvDatasetResult *result, void *user,
                                      GsvDatasetProgressFn progress, GsvDatasetCancelFn cancel,
                                      char *error, int error_size) {
    const auto fail = [&](const char *message) {
        if (error && error_size > 0) std::snprintf(error, error_size, "%s", message);
        return -1;
    };
    if (!request || !result || !request->input || !request->output) return fail("数据准备请求不完整");
    try {
        const gsv::train::PrepareDatasetOptions options{
            .input = request->input, .output = request->output,
            .audio_root = request->audio_root ? request->audio_root : L"",
            .models = request->models ? request->models : L"", .data = request->data ? request->data : L"",
            .device = request->device ? request->device : "cuda",
            .shard_devices = request->shard_devices ? request->shard_devices : "",
            .n_process = request->workers, .reuse_existing = request->reuse_existing != 0,
            .cuda_half = request->cuda_half != 0};
        const auto prepared = gsv::train::prepare_dataset(options, [&] { return cancel && cancel(user); },
            [&](const gsv::train::DatasetProgress &update) {
                if (progress && progress(user, update.finished, update.total, update.line,
                                         update.file.c_str(), update.error.c_str()) != 0)
                    throw std::runtime_error("训练数据准备进度回调失败");
            });
        *result = {prepared.succeeded, prepared.failed, prepared.reused};
        return prepared.cancelled ? 1 : 0;
    } catch (const std::exception &ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("训练数据准备失败");
    }
}
