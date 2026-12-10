#pragma once
#include "lib/workflows/workshop/project/slice_project.h"
#include <functional>
#include <stop_token>

namespace voc::slice_analysis {
using Progress = std::function<void(std::string)>;
struct PreprocessRequest {
    std::string media, role, output_root, denoise_weights;
    bool do_uvr, do_denoise;
    std::string uvr_weight, uvr_name, uvr_device_value, denoise_device_value, transcript;
};
std::string preprocess(const PreprocessRequest &request, std::stop_token token, const Progress &set_phase);
std::vector<SliceCut> transcribe(const SliceSamples &pcm, const std::string &model, bool use_gpu,
                                 std::stop_token token, const Progress &set_phase);
} // namespace voc::slice_analysis
