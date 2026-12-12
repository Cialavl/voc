export module gsv.training.data;
import std;

export extern "C++" {
namespace gsv::train {

struct SliceOptions {
    std::filesystem::path input;
    std::filesystem::path output;
    int threshold_db = -34;
    int min_length_ms = 4000;
    int min_interval_ms = 300;
    int hop_ms = 10;
    int max_silence_ms = 500;
    double peak = 0.9;
    double alpha = 0.25;
    int part = 0;
    int parts = 1;
    int n_process = 4;
};

struct SliceResult {
    std::size_t files = 0;
    std::size_t slices = 0;
    std::size_t failed = 0;
    bool cancelled = false;
};

struct SliceProgress {
    std::size_t finished = 0;
    std::size_t total = 0;
    std::filesystem::path file;
    std::size_t slices = 0;
    std::string error;
};

using SliceProgressFn = std::function<void(const SliceProgress&)>;

// Progress callbacks are serialized. Cancellation keeps slices already written.
SliceResult run_slice_audio(const SliceOptions& options, std::stop_token stop = {},
                            const SliceProgressFn& progress = {});

struct AnnotationOptions {
    std::filesystem::path input, output, audio_root, audio_out;
    std::size_t page_size = 10;
    bool in_place = false;
};

struct AnnotationWindowModel {
    std::function<std::size_t()> size;
    std::function<std::filesystem::path(std::size_t)> audio;
    std::function<std::filesystem::path(std::size_t)> playback_audio;
    std::function<std::string(std::size_t)> text;
    std::function<void(std::size_t, std::string)> set_text;
    std::function<void(const std::vector<std::size_t>&)> erase;
    std::function<void(std::size_t, double)> split;
    std::function<void(const std::vector<std::size_t>&, double)> merge;
    std::function<void()> save;
    std::function<bool()> unsaved;
};

// The session owns the manifest and pending clips for the duration of the view.
using AnnotationView = std::function<void(AnnotationWindowModel, std::size_t, std::size_t)>;
bool edit_annotations(const AnnotationOptions& options, const AnnotationView& view);

struct PrepareDatasetOptions {
    std::filesystem::path input, output, audio_root, models, data;
    std::string device = "cpu";
    std::string shard_devices;
    int n_process = 2;
    bool reuse_existing = false;
    bool cuda_half = true;
};

struct DatasetProgress {
    std::size_t finished = 0, total = 0, line = 0;
    std::string file;
    std::string error;
};

struct PrepareDatasetResult {
    std::size_t succeeded = 0, failed = 0;
    std::filesystem::path output;
    bool cancelled = false;
    bool reused = false;
};

PrepareDatasetResult run_prepare_dataset(const PrepareDatasetOptions& options, std::stop_token stop = {},
    const std::function<void(const DatasetProgress&)>& progress = {});

} // namespace gsv::train
}
