module;
#include <torch/torch.h>

module gsv.acoustic;
import std;
import gsv.model.api;

extern "C++" {
namespace gsv::pipeline {
using torch::Tensor;

namespace {
constexpr double kSpecMin = -12.0;
constexpr double kSpecMax = 2.0;
constexpr std::int64_t kFeatureChannels = 512;

torch::ScalarType acoustic_dtype(const model::ScriptModule& module) {
    return module.dtype() == torch::kHalf ? torch::kHalf : torch::kFloat32;
}
}

Tensor normalize_codes_3d(const Tensor& codes) {
    Tensor result = codes.to(torch::kLong).contiguous();
    if (result.dim() == 3) {
        return result;
    }
    if (result.dim() == 1) {
        return result.reshape({1, 1, -1});
    }
    if (result.dim() == 2 && result.size(0) == 1) {
        return result.unsqueeze(0);
    }
    throw std::runtime_error("encp 输入 codes 形状不支持: " + gsv::model::shape_string(result));
}

Tensor denormalize_spec(const Tensor& normalized) {
    return (normalized + 1.0) / 2.0 * (kSpecMax - kSpecMin) + kSpecMin;
}

void require_mel_shape(const Tensor& mel, const char* who) {
    if (mel.dim() != 3 || mel.size(0) != 1 || mel.size(1) != kMelBins) {
        throw std::runtime_error(std::string(who) + " 输出应为 [1,100,T]，实际 " + gsv::model::shape_string(mel));
    }
}

void require_feature(const Tensor& feature, const char* who) {
    if (feature.dim() != 3 || feature.size(0) != 1 || feature.size(1) != kFeatureChannels) {
        throw std::runtime_error(std::string(who) + " 输出应为 [1,512,T]，实际 " + gsv::model::shape_string(feature));
    }
}

Tensor encode_acoustic_features(model::ScriptModule& encp, const Tensor& codes,
                                const Tensor& phones, const Tensor& ge, double speed) {
    if (speed != 1.0) {
        throw std::runtime_error("模型目录缺少 encp_s1/encp_bridge/encp_s2，无法支持 speed != 1");
    }
    const auto dtype = acoustic_dtype(encp);
    return encp.forward({codes, phones, ge.to(dtype)});
}

Tensor encode_acoustic_features(model::ScriptModule& s1, model::ScriptModule& bridge, model::ScriptModule& s2,
                                const Tensor& codes, const Tensor& phones, const Tensor& ge, double speed) {
    // encp_s1 保持 fp32（图内 attentions conv 不兼容 half）；bridge/s2 可能为 half，
    // 因此在每一层边界按目标模块 dtype 显式转换（不假设整条链 dtype 一致）。
    const auto s1_dtype = acoustic_dtype(s1);
    Tensor y = s1.forward({codes, phones, ge.to(s1_dtype)});  // [1,192,T=codes*2]
    if (speed != 1.0) {
        const auto target = static_cast<std::int64_t>(static_cast<double>(y.size(2)) / speed) + 1;
        y = torch::nn::functional::interpolate(
            y, torch::nn::functional::InterpolateFuncOptions()
                   .size(std::vector<std::int64_t>{target})
                   .mode(torch::kLinear));
    }
    const auto bridge_dtype = acoustic_dtype(bridge);
    Tensor bridge_in = y.scalar_type() == bridge_dtype ? y : y.to(bridge_dtype);
    const Tensor fea50 = bridge.forward({bridge_in});
    const int64_t codes_len = codes.size(2);
    const int64_t valid = (speed == 1.0)
                              ? codes_len * 4
                              : static_cast<std::int64_t>(static_cast<double>(codes_len * 4) / speed) + 1;
    const auto s2_dtype = acoustic_dtype(s2);
    Tensor fea50_in = fea50.scalar_type() == s2_dtype ? fea50 : fea50.to(s2_dtype);
    const int64_t total = fea50_in.size(2) * 2;
    const Tensor mask =
        (torch::arange(total, torch::TensorOptions().dtype(fea50_in.dtype()).device(fea50_in.device())) <
         static_cast<double>(valid))
            .to(fea50_in.dtype())
            .reshape({1, 1, total});
    return s2.forward({fea50_in, mask, ge.to(s2_dtype)});
}
}
}
