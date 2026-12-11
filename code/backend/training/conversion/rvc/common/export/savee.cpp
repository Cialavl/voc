module;
#include <torch/types.h>

module rvc.training.savee;
import std;
import rvc.io;
import rvc.train;

extern "C++" {
namespace rvc::train {
std::expected<void, std::string> export_savee(
    const std::filesystem::path& path, std::unordered_map<std::string, torch::Tensor> weight,
    const rvc::io::Checkpoint& base, int64_t sample_rate, int64_t if_f0, std::string_view version,
    std::string_view base_model, int epoch_done, int epochs, int64_t requested_spk,
    std::span<const SpeakerInfo> resolved_speakers) {
    // 官方 train/process_ckpt.py::savee：weight 剔除 enc_q、权重转 float16（half storage），
    // 字段顺序 {weight, config, info, sr, f0, version}（单说话人无 speaker_info）。
    for (auto it = weight.begin(); it != weight.end();) {
        if (it->first.rfind("enc_q", 0) == 0) {
            it = weight.erase(it);
        } else {
            ++it;
        }
    }
    for (auto& [name, tensor] : weight) {
        (void)name;
        tensor = tensor.detach().to(torch::kCPU).to(torch::kHalf).contiguous();
    }
    rvc::io::WritableCheckpoint payload;
    payload.weight = std::move(weight);
    payload.config = base.config;
    std::string speaker_note;
    if (requested_spk > 1) {
        // 官方 process_ckpt.savee 的 config[-3] = emb_g 行数；speaker_info 为顶层
        // {id,name} 列表（推理侧按它显示名字、校验 sid）。
        if (payload.config.size() < 3) {
            return std::unexpected("底模 config 长度不足，无法写入 spk_embed_dim");
        }
        payload.config[payload.config.size() - 3] = rvc::io::Value::integer(requested_spk);
        rvc::io::Value speakers = rvc::io::Value::list({});
        for (const auto& speaker : resolved_speakers) {
            rvc::io::Value item = rvc::io::Value::dict();
            item.set(rvc::io::Value::string("id"), rvc::io::Value::integer(speaker.id));
            item.set(rvc::io::Value::string("name"),
                     rvc::io::Value::string(speaker.name));
            speakers.append(std::move(item));
        }
        payload.speaker_info = std::move(speakers);
        speaker_note = std::format(" · multispeaker n_spk={}（官方口径 {} 行）",
                                   requested_spk, kOfficialSpkEmbedDim);
    }
    payload.info = "cpp-trained from " + std::string(base_model) + " · epoch " +
                   std::to_string(epoch_done) + "/" + std::to_string(epochs) + speaker_note;
    payload.sr = sample_rate;
    payload.f0 = if_f0;
    payload.version = version;
    return rvc::io::save_checkpoint(path, payload);
}
}
}
