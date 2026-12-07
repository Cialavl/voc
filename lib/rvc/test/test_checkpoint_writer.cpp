// test_checkpoint_writer.cpp —— torch.save 兼容 .pth 写入器往返测试。
// 在 RVC 仓库根目录运行（需要 assets/weights/f0G48k_infer.pth）。
#include "rvc/io/checkpoint.hpp"
#include "rvc/io/checkpoint_writer.hpp"
#include "test_util.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <string>

namespace {

bool same_value(const rvc::io::Value& a, const rvc::io::Value& b) {
    if (a.kind() != b.kind()) return false;
    switch (a.kind()) {
    case rvc::io::Value::Kind::Null: return true;
    case rvc::io::Value::Kind::Bool: return a.as_bool() == b.as_bool();
    case rvc::io::Value::Kind::Int: return a.as_int() == b.as_int();
    case rvc::io::Value::Kind::Double: return a.as_double() == b.as_double();
    case rvc::io::Value::Kind::String: return a.as_string() == b.as_string();
    case rvc::io::Value::Kind::Bytes: return a.as_bytes() == b.as_bytes();
    case rvc::io::Value::Kind::List:
    case rvc::io::Value::Kind::Tuple: {
        const auto& x = a.as_sequence();
        const auto& y = b.as_sequence();
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!same_value(x[i], y[i])) return false;
        }
        return true;
    }
    case rvc::io::Value::Kind::Dict: {
        const auto& x = a.as_dict();
        const auto& y = b.as_dict();
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!same_value(x[i].first, y[i].first) || !same_value(x[i].second, y[i].second)) return false;
        }
        return true;
    }
    case rvc::io::Value::Kind::Tensor: return false;   // 本格式不使用
    case rvc::io::Value::Kind::Global: return a.global_module() == b.global_module() && a.global_name() == b.global_name();
    }
    return false;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;

    auto loaded = rvc::io::load_checkpoint("assets/weights/f0G48k_infer.pth");
    if (!loaded) {
        std::printf("[FATAL] %s\n", loaded.error().c_str());
        return 2;
    }
    rvc::io::WritableCheckpoint payload;
    payload.weight = loaded->weight;
    payload.config = loaded->config;
    payload.info = "checkpoint writer roundtrip";
    payload.version = "v2";
    payload.sr = 48000;
    payload.f0 = 1;

    const std::string out_path = "rvc_cpp/out/tmp_ckpt_roundtrip.pth";
    auto saved = rvc::io::save_checkpoint(out_path, payload);
    if (!saved) {
        std::printf("[FATAL] save: %s\n", saved.error().c_str());
        return 2;
    }
    std::printf("[writer] 写入 %s\n", out_path.c_str());

    auto roundtrip = rvc::io::load_checkpoint(out_path);
    if (!roundtrip) {
        std::printf("[FATAL] reload: %s\n", roundtrip.error().c_str());
        return 2;
    }
    report.check("weight_count", torch::tensor({static_cast<double>(roundtrip->weight.size())}),
                 torch::tensor({static_cast<double>(payload.weight.size())}), 0.0);

    int mismatched = 0;
    double max_abs = 0.0;
    for (const auto& [name, tensor] : payload.weight) {
        const auto it = roundtrip->weight.find(name);
        if (it == roundtrip->weight.end() || it->second.sizes() != tensor.sizes()
            || it->second.scalar_type() != tensor.scalar_type()) {
            ++mismatched;
            continue;
        }
        const auto diff = (it->second.to(torch::kFloat32) - tensor.to(torch::kFloat32)).abs().max().item<double>();
        max_abs = std::max(max_abs, diff);
    }
    std::printf("[writer] 权重往返 max_abs=%.9f（形状/类型不一致 %d 个）\n", max_abs, mismatched);
    report.check("weight_roundtrip_max_abs", torch::tensor({max_abs}), torch::tensor({0.0}), 0.0);
    report.check("weight_shapes", torch::tensor({static_cast<double>(mismatched)}), torch::tensor({0.0}), 0.0);

    bool config_same = payload.config.size() == roundtrip->config.size();
    if (config_same) {
        for (size_t i = 0; i < payload.config.size(); ++i) {
            if (!same_value(payload.config[i], roundtrip->config[i])) {
                config_same = false;
                break;
            }
        }
    }
    report.check("config_roundtrip", torch::tensor({config_same ? 1.0 : 0.0}), torch::tensor({1.0}), 0.0);

    // 小张量（half）也要能写读
    rvc::io::WritableCheckpoint tiny;
    tiny.weight["a"] = torch::tensor({1.0f, -2.5f});
    tiny.weight["h"] = torch::tensor({0.5f, 0.25f}, torch::TensorOptions().dtype(torch::kFloat16));
    tiny.config = {rvc::io::Value::integer(3), rvc::io::Value::string("x"), rvc::io::Value::real(0.5)};
    tiny.info = "tiny";
    tiny.sr = 32000;
    tiny.f0 = 0;
    tiny.version = "v1";
    const std::string tiny_path = "rvc_cpp/out/tmp_ckpt_tiny.pth";
    report.check("tiny_save", torch::tensor({rvc::io::save_checkpoint(tiny_path, tiny) ? 1.0 : 0.0}),
                 torch::tensor({1.0}), 0.0);
    auto tiny_back = rvc::io::load_checkpoint(tiny_path);
    report.check("tiny_reload", torch::tensor({tiny_back ? 1.0 : 0.0}), torch::tensor({1.0}), 0.0);
    if (tiny_back) {
        report.check("tiny_float", tiny_back->weight.at("a"), torch::tensor({1.0f, -2.5f}), 0.0);
        report.check("tiny_half", tiny_back->weight.at("h").to(torch::kFloat32),
                     torch::tensor({0.5f, 0.25f}), 0.0);
        report.check("tiny_config_size", torch::tensor({static_cast<double>(tiny_back->config.size())}),
                     torch::tensor({3.0}), 0.0);
        std::printf("[writer] tiny config: [%s]\n", tiny_back->config.empty() ? "" : tiny_back->config[0].debug().c_str());
    }

    // ---- speaker_info 规范化（官方 train/process_ckpt.py::normalize_speaker_info 与
    //      infer/vc/modules.py::normalized_speaker_info 的语义）----
    {
        rvc::io::Checkpoint named;
        named.weight["emb_g.weight"] = torch::zeros({7, 4});
        named.metadata["speaker_info"] = rvc::io::Value::list({
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(5)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("Alice")}}),
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(1)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("Bob")}}),
            // 重复 id（保留先出现的）、越界 id（>= n_spk）、负 id、空名字、非 dict：全部过滤
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(1)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("Bob2")}}),
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(9)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("Out")}}),
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(-1)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("Neg")}}),
            rvc::io::Value::dict({{rvc::io::Value::string("id"), rvc::io::Value::integer(3)},
                                  {rvc::io::Value::string("name"), rvc::io::Value::string("")}}),
            rvc::io::Value::string("garbage"),
        });
        const auto count = rvc::io::speaker_count(named);
        const auto speakers = rvc::io::parse_speaker_info(named, count);
        report.check_condition("speaker_count_emb_g", count == 7);
        report.check_condition("speaker_info_size", speakers.size() == 2);
        report.check_condition("speaker_info_sorted",
                               speakers.size() == 2 && speakers[0].id == 1 && speakers[0].name == "Bob" &&
                                   speakers[1].id == 5 && speakers[1].name == "Alice");

        // 无 speaker_info：返回空列表（推理侧回退到 0..n_spk-1 滑条）
        rvc::io::Checkpoint bare;
        bare.weight["emb_g.weight"] = torch::zeros({109, 256});
        report.check_condition("speaker_info_absent", rvc::io::parse_speaker_info(bare, 109).empty());

        // 无 emb_g：speaker_count 用官方 config[15]（spk_embed_dim）兜底
        rvc::io::Checkpoint config_only;
        config_only.config.assign(18, rvc::io::Value::integer(0));
        config_only.config[15] = rvc::io::Value::integer(109);
        report.check_condition("speaker_count_config_fallback", rvc::io::speaker_count(config_only) == 109);
    }

    std::printf("[writer] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
