export module voc.training.synthesis.gsv.dataset_gpu;
import std;

export extern "C" {
struct GsvDatasetRequest {
    const wchar_t *input, *output, *audio_root, *models, *data;
    const char *device, *shard_devices;
    int workers, reuse_existing, cuda_half;
};

struct GsvDatasetResult {
    std::size_t succeeded, failed;
    int reused;
};

using GsvDatasetProgressFn = int (*)(void *, std::size_t finished, std::size_t total, std::size_t line,
                                     const char *file, const char *error);
using GsvDatasetCancelFn = int (*)(void *);

// Returns 0 on completion, 1 on cancellation, and a negative value on error.
int gsv_prepare_dataset_gpu(const GsvDatasetRequest *, GsvDatasetResult *, void *user,
                            GsvDatasetProgressFn, GsvDatasetCancelFn, char *error, int error_size);
}
