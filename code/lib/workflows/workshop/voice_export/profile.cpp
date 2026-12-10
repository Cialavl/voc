#include "lib/workflows/workshop/voice_export/profile.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <torch/script.h>
#include <torch/serialize.h>
#include <torch/csrc/jit/api/compilation_unit.h>

#include <format>
#include <stdexcept>
#include <vector>

namespace voc::vocsp {
namespace {

// 直接构造脚本模块：Module(QualifiedName) 会新建一个空 ClassType 与 CompilationUnit，
// 再 register_buffer 挂上两个张量即可序列化成 TorchScript 归档。
// （CompilationUnit(source) 只接受函数定义，不接受 class 定义，所以不能走脚本源码。）
bool try_write_script_module(const torch::Tensor& wav, const torch::Tensor& dur, const std::string& path,
                             std::string* why) {
    try {
        torch::jit::Module module(c10::QualifiedName("Profile"));
        module.register_buffer("prompt_wav", wav);
        module.register_buffer("prompt_dur", dur);
        module.save(voc::utf8_to_ansi(path));   // torch 的窄字符 API 只认 ANSI 路径
        return true;
    } catch (const std::exception& e) {
        if (why) *why = e.what();
        return false;
    }
}

// libtorch 的序列化只覆盖 at::Tensor / vector<Tensor> / map<string,Tensor>，用 2 元素向量表达
void write_tensor_pair(const torch::Tensor& wav, const torch::Tensor& dur, const std::string& path) {
    torch::save(std::vector<torch::Tensor>{wav, dur}, voc::utf8_to_ansi(path));
}

} // namespace

ProfileInfo write_profile(const std::vector<float>& chunk, int hop, int offset, const std::string& utf8_path) {
    if (chunk.empty()) throw std::runtime_error("参考音为空，无法生成 profile.pt");
    if (hop <= 0) throw std::runtime_error("hop 必须为正");

    const std::size_t usable = chunk.size() / static_cast<std::size_t>(hop) * static_cast<std::size_t>(hop);
    if (usable == 0) throw std::runtime_error("参考音短于一个音频帧（hop=" + std::to_string(hop) + "）");

    const auto frames = static_cast<std::int64_t>(usable / static_cast<std::size_t>(hop));
    std::vector<float> padded(chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(usable));
    padded.resize(usable + static_cast<std::size_t>(hop) * static_cast<std::size_t>(offset), 0.0f);

    auto wav = torch::from_blob(padded.data(), {1, 1, static_cast<std::int64_t>(padded.size())}, torch::kFloat32).clone();
    auto dur = torch::tensor({frames}, torch::kLong);

    ProfileInfo info;
    info.frames = frames;

    std::string why;
    if (try_write_script_module(wav, dur, utf8_path, &why)) {
        info.format = ProfileFormat::ScriptModule;
        return info;
    }
    write_tensor_pair(wav, dur, utf8_path);
    info.format = ProfileFormat::TensorPair;
    info.detail = why;
    return info;
}

bool verify_profile(const std::string& utf8_path, std::int64_t expected_frames, std::string& error) {
    const std::string ansi_path = voc::utf8_to_ansi(utf8_path);
    torch::Tensor wav, dur;
    try {
        auto pack = torch::jit::load(ansi_path);
        wav = pack.attr("prompt_wav").toTensor();
        dur = pack.attr("prompt_dur").toTensor();
    } catch (const std::exception&) {
        try {
            std::vector<torch::Tensor> pair;
            torch::load(pair, ansi_path);
            if (pair.size() != 2) throw std::runtime_error("张量向量长度不是 2");
            wav = pair[0];
            dur = pair[1];
        } catch (const std::exception& e) {
            error = std::format("读取失败：{}", e.what());
            return false;
        }
    }

    if (wav.dim() != 3 || wav.size(0) != 1 || wav.size(1) != 1) {
        error = std::format("prompt_wav 形状异常：{}", wav.sizes().vec());
        return false;
    }
    if (wav.scalar_type() != torch::kFloat32) {
        error = "prompt_wav 不是 float32";
        return false;
    }
    if (dur.numel() != 1) {
        error = std::format("prompt_dur 元素数异常：{}", dur.numel());
        return false;
    }
    const auto frames = dur.item<std::int64_t>();
    if (frames != expected_frames) {
        error = std::format("prompt_dur={} 与期望 {} 不一致", frames, expected_frames);
        return false;
    }
    return true;
}

} // namespace voc::vocsp
