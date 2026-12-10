#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string>
#include <vector>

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

std::vector<UvrPreset> list_uvr_presets(const std::filesystem::path& root = {});
AudioBatchResult run_uvr(const UvrOptions& options, std::stop_token stop = {},
                         const AudioBatchProgressFn& progress = {});

struct DenoiseOptions {
    std::vector<std::filesystem::path> inputs;
    std::filesystem::path output, weights;
    std::string device = "cpu";
};

AudioBatchResult run_denoise(const DenoiseOptions& options, std::stop_token stop = {},
                             const AudioBatchProgressFn& progress = {});

struct AnnotationOptions {
    std::filesystem::path input, output, audio_root, audio_out;
    std::size_t page_size = 10;
    bool in_place = false;
};

// Opens the editor on the calling UI thread. Returns true if a manifest was saved.
bool run_annotation_editor(const AnnotationOptions& options, void* owner_window = nullptr);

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
