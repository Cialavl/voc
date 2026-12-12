export module voc.models.audio_batch;
import std;

export extern "C++" {
namespace gsv::train {

struct AudioBatchProgress {
    std::size_t finished = 0;
    std::size_t total = 0;
    std::filesystem::path file;
    std::string error;
};

struct AudioBatchResult {
    std::size_t succeeded = 0;
    std::size_t failed = 0;
    std::size_t outputs = 0;
    bool cancelled = false;
};

using AudioBatchProgressFn = std::function<void(const AudioBatchProgress&)>;

struct UvrPreset {
    std::string name;
    std::filesystem::path path;
    bool directory = false;
};

struct UvrOptions {
    std::vector<std::filesystem::path> inputs;
    std::filesystem::path output, weights, config, vocal_dir, instrument_dir, models_dir;
    std::string preset;
    std::string device = "cpu";
    std::string format = "flac";
    int bitrate = 192;
    int aggression = 10;
};

std::vector<UvrPreset> list_uvr_presets(const std::filesystem::path& root = {}, std::stop_token stop = {});
AudioBatchResult run_uvr(const UvrOptions& options, std::stop_token stop = {},
                         const AudioBatchProgressFn& progress = {});

struct DenoiseOptions {
    std::vector<std::filesystem::path> inputs;
    std::filesystem::path output, weights;
    std::string device = "cpu";
};

AudioBatchResult run_denoise(const DenoiseOptions& options, std::stop_token stop = {},
                             const AudioBatchProgressFn& progress = {});

} // namespace gsv::train
}
