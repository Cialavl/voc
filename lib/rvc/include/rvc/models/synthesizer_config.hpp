#pragma once

#include "rvc/io/checkpoint.hpp"

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace rvc::models {

/// RVC 生成器的结构参数（对应 .pth 里的 config 列表，见 train/process_ckpt.py::savee）。
struct SynthesizerConfig {
    int64_t spec_channels = 0;
    int64_t segment_size = 0;
    int64_t inter_channels = 0;
    int64_t hidden_channels = 0;
    int64_t filter_channels = 0;
    int64_t n_heads = 0;
    int64_t n_layers = 0;
    int64_t kernel_size = 0;
    double p_dropout = 0.0;
    std::string resblock = "1";
    std::vector<int64_t> resblock_kernel_sizes;
    std::vector<std::vector<int64_t>> resblock_dilation_sizes;
    std::vector<int64_t> upsample_rates;
    int64_t upsample_initial_channel = 0;
    std::vector<int64_t> upsample_kernel_sizes;
    int64_t spk_embed_dim = 0;
    int64_t gin_channels = 0;
    int64_t sr = 0;

    /// "v1"（256 维 HuBERT 特征）或 "v2"（768 维）。
    std::string version = "v1";
    /// 1 = 使用音高（NSF），0 = 不使用。
    int64_t if_f0 = 1;

    /// enc_p 输入通道：v1=256，v2=768。
    int64_t text_channels() const { return version == "v2" ? 768 : 256; }
    /// 帧率（100 Hz 特征 → 采样率倍数）。
    int64_t hop_length() const { return sr / 100; }
};

std::expected<SynthesizerConfig, std::string> parse_synthesizer_config(const io::Checkpoint& checkpoint);

}  // namespace rvc::models
