module;
#include <torch/types.h>

export module rvc.training.savee;
import std;
import rvc.io;
import rvc.train;

export extern "C++" {

namespace rvc::train {
std::expected<void, std::string> export_savee(
    const std::filesystem::path& path, std::unordered_map<std::string, torch::Tensor> weight,
    const rvc::io::Checkpoint& base, int64_t sample_rate, int64_t if_f0, std::string_view version,
    std::string_view base_model, int epoch, int epochs, int64_t requested_spk,
    std::span<const SpeakerInfo> speakers);
}

}
