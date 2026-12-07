#pragma once
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>

// These settings can occur in portable PyMSS presets. The source model only
// uses them for computation on an MPS device.
inline bool pymss_mps_parameter(std::string_view key, std::string_view value) {
    bool valid = false;
    if (key == "mps_attention_backend")
        valid = value == "torch" || value == "mlx" || value == "mlx_attention" || value == "mlx_transformer";
    else if (key == "mps_model_backend")
        valid = value == "torch" || value == "mlx_full";
    else if (key == "mps_model_compute_dtype")
        valid = value == "float16" || value == "fp16" || value == "float32" || value == "fp32";
    else if (key == "mps_mlx_clear_cache")
        valid = value == "true" || value == "false";
    else if (key == "mps_mlx_min_tokens") {
        int tokens = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), tokens);
        valid = error == std::errc{} && end == value.data() + value.size();
    } else return false;
    if (!valid) throw std::invalid_argument("Invalid PyMSS value for " + std::string(key));
    return true;
}
