#pragma once
#include "rvc/models/vr_options.hpp"

#include "rvc/io/audio_encoder.hpp"
#include "rvc/models/legacy_demix_options.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace rvc::pipeline {

struct SeparationPreset {
    std::string_view id, weights, config, primary_suffix, residual_suffix;
    int batch, overlap;
    std::string_view model_type;
};

std::span<const SeparationPreset> separation_presets();

struct SeparationRequest {
    std::filesystem::path input, output, primary, secondary, weights, config;
    std::filesystem::path models = "assets/pymss_weights";
    std::string device = "cpu", preset_id;
    io::AudioFormat format = io::AudioFormat::Wav;
    int bitrate = 320, overlap = -1, batch = 0;
    std::vector<std::filesystem::path> inputs;
    bool tta = false;
    bool save_as_folder = false;
    int wav_bits = 32, flac_bits = 24;
    std::optional<int> chunk_samples;
    std::optional<bool> standardize;
    bool normalize_outputs = false;
    models::LegacyDemixOptions legacy;
    models::VrInferenceOptions vr;
    std::optional<int> stem_batch_size;
    std::optional<std::string> mask_mode;
    std::optional<std::string> cuda_attention_backend;
    std::vector<int> cuda_device_ids;
    std::optional<std::string> model_dtype;
    bool pymss_config = false;
};

struct SeparationResult {
    std::size_t total = 0, completed = 0, failed = 0;
    bool cancelled = false;
};

struct SeparationProgress {
    std::size_t processed, total;
    std::string message;
    bool error = false;
    float file_fraction = 0.0f;
};

SeparationResult separate_audio(const SeparationRequest& request, std::stop_token stop = {},
    const std::function<void(SeparationProgress)>& progress = {});

} // namespace rvc::pipeline
