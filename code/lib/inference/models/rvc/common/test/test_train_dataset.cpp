// rvc_test_train_dataset —— M-T3/M-T6 训练数据集构建器验收测试（CPU）。
//
// M-T6 追加：
//   - manifest 每段新增 rms 字段、Sample.rms 读回一致；
//   - dataset 默认开启 RVC preprocess.py 的 48Hz 高通 + 峰值归一化（DatasetOptions.highpass/normalize）；
//   - 与 Python 参考对齐：rvc_cpp/out/ref/dataset_preprocess/python_run1_hp_norm_48k.wav
//     （由 code/tools/ref/dump_dataset_preprocess_ref.py 生成），max_abs <= 1e-4；
//   - highpass=false/normalize=false 时与旧行为逐位一致；normalize 单独开启时满足 norm_write 公式。
//
// 构建（voc 仓库）：
//   cmake -S code -B out/build/voc \
//         -G "Visual Studio 18 2026" -A x64 -DTVLIB_WITH_CUDA=ON -DRVC_BUILD_DEV_TESTS=ON
//   cmake --build out/build/voc --config Release --target rvc_test_train_dataset --parallel 12
// 运行：out/bin/rvc_test_train_dataset.exe
//
// 数据/模型来自 RVC 仓库（路径回退：cwd 相对 → $RVC_ROOT 或默认子目录 Retrieval-based-Voice-Conversion-WebUI）：
//   rvc_cpp/out/ref/ab_compare/ako/python_run1.wav（48 kHz / 8.34 s）
//   assets/hubert_base/{pytorch_model.bin, config.json}
//   assets/rmvpe/rmvpe.pt
// Wave1 追加（官方 81eed5e 训练数据链互操作）：
//   - 官方布局产物（0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature*/filelist.txt/config.json）
//     与官方 filelist 解析/样本装载逐位对比（emit_official_layout）；
//   - 官方 3_feature*.npy 目录 → FAISS 索引特征分组（train_index.py:105-119）；
//   - 官方 filelist 直接训练 1 epoch（TrainOptions.filelist_path）；
//   - n_process 并行预处理 / F0 / HuBERT 与串行产物逐字节一致；
//   - 单说话人素材目录（DatasetOptions.input_dir，官方 webui.py:2262-2266）。
//
// 输出：<RVC 仓库>/rvc_cpp/out/ref/train_dataset/

#include "rvc/core/audio.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/official_dataset.hpp"
#include "rvc/train/trainer.hpp"

#include <boost/json.hpp>

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kDefaultRvcRoot =
    "Retrieval-based-Voice-Conversion-WebUI";

std::string to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path rvc_root() {
    if (const char* env = std::getenv("RVC_ROOT"); env != nullptr && *env != '\0') {
        return rvc::core::utf8_path(env);
    }
    return rvc::core::utf8_path(kDefaultRvcRoot);
}

/// 先按 cwd 相对路径找，再回退到 RVC 仓库根目录。
std::filesystem::path resolve_input(const std::string& relative) {
    const auto local = rvc::core::utf8_path(relative);
    if (std::filesystem::exists(local)) {
        return std::filesystem::absolute(local);
    }
    const auto rooted = rvc_root() / rvc::core::utf8_path(relative);
    if (std::filesystem::exists(rooted)) {
        return rooted;
    }
    std::printf("[FATAL] 找不到输入：%s（cwd=%s / RVC_ROOT=%s）\n", relative.c_str(),
                to_utf8(std::filesystem::current_path()).c_str(), to_utf8(rvc_root()).c_str());
    std::exit(2);
}

/// 输出目录：优先使用 cwd 下的 rvc_cpp/out/ref（与其它 rvc 测试一致），否则用 RVC 仓库下的。
std::filesystem::path output_base() {
    const auto local = rvc::core::utf8_path("rvc_cpp/out/ref");
    if (std::filesystem::exists(local)) {
        return std::filesystem::absolute(local);
    }
    const auto rooted = rvc_root() / rvc::core::utf8_path("rvc_cpp/out/ref");
    std::error_code error;
    std::filesystem::create_directories(rooted, error);
    if (error) {
        std::printf("[FATAL] 无法创建输出目录：%s\n", to_utf8(rooted).c_str());
        std::exit(2);
    }
    return rooted;
}

double elapsed_seconds(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

bool tensor_is_finite(const torch::Tensor& tensor) {
    return torch::isfinite(tensor.detach().to(torch::kCPU)).all().item<bool>();
}

struct ManifestEntryInfo {
    std::string feats;
    std::string src;
    double duration = 0.0;
    int64_t hubert_frames = 0;
    int64_t spec_frames = 0;
    double rms = 0.0;
    std::vector<int64_t> audio_shape;
};

/// 读文件全部字节（逐字节对比产物用）。
std::vector<char> read_file_bytes(const std::string& path) {
    std::ifstream stream(rvc::core::utf8_path(path), std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(stream)),
                             std::istreambuf_iterator<char>());
}

/// 张量逐位相等（CPU 对比；dtype/形状必须一致）。
bool same_tensor(const torch::Tensor& left, const torch::Tensor& right) {
    if (!left.defined() || !right.defined()) {
        return left.defined() == right.defined();
    }
    if (left.sizes() != right.sizes() || left.scalar_type() != right.scalar_type()) {
        return false;
    }
    const auto a = left.detach().to(torch::kCPU).contiguous();
    const auto b = right.detach().to(torch::kCPU).contiguous();
    if (a.numel() == 0) {
        return true;
    }
    return (a == b).all().item<bool>();
}

/// 同 resolve_input，但找不到时返回 nullopt（参考数据缺失时测试打印提示而不是直接退出）。
std::optional<std::filesystem::path> try_resolve_input(const std::string& relative) {
    const auto local = rvc::core::utf8_path(relative);
    if (std::filesystem::exists(local)) {
        return std::filesystem::absolute(local);
    }
    const auto rooted = rvc_root() / rvc::core::utf8_path(relative);
    if (std::filesystem::exists(rooted)) {
        return rooted;
    }
    return std::nullopt;
}

/// 读 manifest 的 highpass/normalize 根字段（缺字段时按 true 兼容旧 manifest）。
std::pair<bool, bool> read_manifest_flags(const std::string& manifest_path) {
    std::ifstream stream(rvc::core::utf8_path(manifest_path), std::ios::binary);
    if (!stream) {
        return {true, true};
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    const auto root_value = boost::json::parse(text);
    const auto& root = root_value.as_object();
    bool highpass = true;
    bool normalize = true;
    if (const auto* value = root.if_contains("highpass"); value != nullptr && value->is_bool()) {
        highpass = value->as_bool();
    }
    if (const auto* value = root.if_contains("normalize"); value != nullptr && value->is_bool()) {
        normalize = value->as_bool();
    }
    return {highpass, normalize};
}

/// manifest 根字段 "mel"（P0-3 起记录；旧 manifest 无该节）。
struct ManifestMelInfo {
    bool present = false;
    int64_t n_fft = 0;
    int64_t hop_length = 0;
    int64_t win_length = 0;
    int64_t n_mels = 0;
    double fmin = 0.0;
    double fmax = 0.0;
    bool center = true;
};

ManifestMelInfo read_manifest_mel(const std::string& manifest_path) {
    ManifestMelInfo info;
    try {
        std::ifstream stream(rvc::core::utf8_path(manifest_path), std::ios::binary);
        if (!stream) {
            return info;
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const auto root = boost::json::parse(text).as_object();
        const auto* mel = root.if_contains("mel");
        if (mel == nullptr || !mel->is_object()) {
            return info;
        }
        const auto& object = mel->as_object();
        const auto number = [&object](const char* key) {
            const auto& value = object.at(key);
            return value.is_double() ? value.to_number<double>()
                                     : static_cast<double>(value.to_number<int64_t>());
        };
        info.present = true;
        info.n_fft = object.at("n_fft").to_number<int64_t>();
        info.hop_length = object.at("hop_length").to_number<int64_t>();
        info.win_length = object.at("win_length").to_number<int64_t>();
        info.n_mels = object.at("n_mels").to_number<int64_t>();
        info.fmin = number("fmin");
        info.fmax = number("fmax");
        info.center = object.at("center").is_bool() && object.at("center").as_bool();
        return info;
    } catch (const std::exception&) {
        return ManifestMelInfo{};
    }
}

/// manifest 根字段里的 official_slicer/official_* 参数（缺字段时按默认值）。
struct OfficialFlags {
    bool official_slicer = false;
    double per_seconds = 3.7;
    double overlap_seconds = 0.3;
    double tail_seconds = 4.0;
};

double json_number_or(const boost::json::object& object, const char* key, double fallback) {
    const auto* value = object.if_contains(key);
    if (value == nullptr) {
        return fallback;
    }
    if (value->is_double()) {
        return value->to_number<double>();
    }
    if (value->is_int64() || value->is_uint64()) {
        return static_cast<double>(value->to_number<int64_t>());
    }
    return fallback;
}

OfficialFlags read_manifest_official_flags(const std::string& manifest_path) {
    OfficialFlags flags;
    std::ifstream stream(rvc::core::utf8_path(manifest_path), std::ios::binary);
    if (!stream) {
        return flags;
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    try {
        const auto root_value = boost::json::parse(text);
        const auto& root = root_value.as_object();
        if (const auto* value = root.if_contains("official_slicer");
            value != nullptr && value->is_bool()) {
            flags.official_slicer = value->as_bool();
        }
        flags.per_seconds = json_number_or(root, "official_per_seconds", flags.per_seconds);
        flags.overlap_seconds =
            json_number_or(root, "official_overlap_seconds", flags.overlap_seconds);
        flags.tail_seconds = json_number_or(root, "official_tail_seconds", flags.tail_seconds);
    } catch (const std::exception&) {
        // 解析失败返回默认值，由调用方断言字段。
    }
    return flags;
}

/// Python 官方预处理参考（code/tools/ref/dump_dataset_official_ref.py 的 manifest.json）。
struct OfficialChunkRef {
    std::string wav;
    int64_t samples = 0;
    double duration = 0.0;
    double rms = 0.0;
    int64_t begin = 0;
};

struct OfficialRefData {
    double per_seconds = 0.0;
    double overlap_seconds = 0.0;
    double tail_seconds = 0.0;
    std::vector<OfficialChunkRef> chunks;
};

std::optional<OfficialRefData> read_official_ref(const std::filesystem::path& manifest_path) {
    try {
        std::ifstream stream(manifest_path, std::ios::binary);
        if (!stream) {
            return std::nullopt;
        }
        const std::string text((std::istreambuf_iterator<char>(stream)),
                               std::istreambuf_iterator<char>());
        const auto root_value = boost::json::parse(text);
        const auto& root = root_value.as_object();
        const auto number = [](const boost::json::object& object, const char* key) {
            const auto& value = object.at(key);
            return value.is_double() ? value.to_number<double>()
                                     : static_cast<double>(value.to_number<int64_t>());
        };
        OfficialRefData data;
        const auto& params = root.at("chunk_params").as_object();
        data.per_seconds = number(params, "per_seconds");
        data.overlap_seconds = number(params, "overlap_seconds");
        data.tail_seconds = number(params, "tail_seconds");
        for (const auto& item : root.at("chunks").as_array()) {
            const auto& object = item.as_object();
            OfficialChunkRef chunk;
            chunk.wav = std::string{object.at("wav").as_string().c_str()};
            chunk.samples = object.at("samples").to_number<int64_t>();
            chunk.duration = number(object, "duration");
            chunk.rms = number(object, "rms");
            chunk.begin = object.at("begin").to_number<int64_t>();
            data.chunks.push_back(std::move(chunk));
        }
        return data;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::vector<ManifestEntryInfo> read_manifest_entries(const std::string& manifest_path) {
    std::vector<ManifestEntryInfo> entries;
    std::ifstream stream(rvc::core::utf8_path(manifest_path), std::ios::binary);
    if (!stream) {
        return entries;
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    const auto root_value = boost::json::parse(text);
    const auto& root = root_value.as_object();
    for (const auto& item : root.at("samples").as_array()) {
        const auto& object = item.as_object();
        ManifestEntryInfo info;
        info.feats = std::string{object.at("feats").as_string().c_str()};
        info.src = std::string{object.at("src").as_string().c_str()};
        info.duration = object.at("duration").as_double();
        info.hubert_frames = object.at("hubert_frames").to_number<int64_t>();
        info.spec_frames = object.at("spec_frames").to_number<int64_t>();
        if (const auto* value = object.if_contains("rms"); value != nullptr) {
            info.rms = value->is_double() ? value->as_double()
                                          : static_cast<double>(value->to_number<int64_t>());
        }
        if (const auto* value = object.if_contains("audio_shape"); value != nullptr) {
            for (const auto& dimension : value->as_array()) {
                info.audio_shape.push_back(dimension.to_number<int64_t>());
            }
        }
        entries.push_back(std::move(info));
    }
    return entries;
}

}  // namespace

int main() {
    std::printf("=== rvc_test_train_dataset ===\n");
    std::printf("[paths] cwd=%s\n", to_utf8(std::filesystem::current_path()).c_str());

    const auto wav = to_utf8(resolve_input("rvc_cpp/out/ref/ab_compare/ako/python_run1.wav"));
    const auto hubert_weights = to_utf8(resolve_input("assets/hubert_base/pytorch_model.bin"));
    const auto hubert_config = to_utf8(resolve_input("assets/hubert_base/config.json"));
    const auto rmvpe_weights = to_utf8(resolve_input("assets/rmvpe/rmvpe.pt"));
    const auto dataset_dir = to_utf8(output_base() / rvc::core::utf8_path("train_dataset"));
    const auto nof0_dir = to_utf8(output_base() / rvc::core::utf8_path("train_dataset_nof0"));
    std::printf("[paths] wav=%s\n", wav.c_str());
    std::printf("[paths] dataset=%s\n", dataset_dir.c_str());

    int failures = 0;
    const auto check = [&failures](const char* name, bool condition, const std::string& detail) {
        if (condition) {
            std::printf("[PASS] %-28s %s\n", name, detail.c_str());
            return true;
        }
        ++failures;
        std::printf("[FAIL] %-28s %s\n", name, detail.c_str());
        return false;
    };
    const auto log = [](int level, const std::string& message) {
        std::printf("[log%d] %s\n", level, message.c_str());
    };

    // ---- 主用例：48 kHz / v2 / if_f0=true ----
    rvc::train::DatasetOptions options;
    options.dataset_dir = dataset_dir;
    options.wavs = {wav};
    options.hubert_weights = hubert_weights;
    options.hubert_config = hubert_config;
    options.rmvpe_weights = rmvpe_weights;
    options.sample_rate = 48000;
    options.if_f0 = true;
    options.version = "v2";
    options.min_seconds = 3.0;
    options.max_seconds = 10.0;
    options.max_seconds_total = 0;
    options.device = torch::kCPU;
    options.overwrite = true;
    options.seed = 1234;
    options.highpass = true;   // M-T6 默认值，显式写出便于阅读
    options.normalize = true;

    const rvc::train::DatasetProgress progress;
    const auto build_started = std::chrono::steady_clock::now();
    auto summary = rvc::train::build_dataset(options, progress, log);
    const double build_seconds = elapsed_seconds(build_started);
    if (!summary) {
        std::printf("[FATAL] build_dataset 失败：%s\n", summary.error().c_str());
        return 2;
    }
    std::printf(
        "[summary] segments=%d seconds=%.2f skipped=%d manifest=%s build=%.2fs\n",
        summary->segments, summary->seconds, summary->skipped,
        summary->manifest_path.c_str(), build_seconds);

    check("segments_ge_1", summary->segments >= 1,
          "segments=" + std::to_string(summary->segments));
    check("seconds_positive", summary->seconds > 0.0,
          std::format("seconds={:.2f}", summary->seconds));
    check("build_under_60s", build_seconds < 60.0, std::format("build={:.2f}s", build_seconds));
    check("manifest_exists", std::filesystem::exists(rvc::core::utf8_path(summary->manifest_path)),
          summary->manifest_path);
    const auto entries = read_manifest_entries(summary->manifest_path);
    check("manifest_entries", entries.size() == static_cast<size_t>(summary->segments),
          std::format("entries={} segments={}", entries.size(), summary->segments));
    check("sample_count",
          rvc::train::sample_count(summary->manifest_path) == static_cast<size_t>(summary->segments),
          std::format("count={}", rvc::train::sample_count(summary->manifest_path)));
    const auto flags = read_manifest_flags(summary->manifest_path);
    check("manifest_preprocess_flags", flags.first && flags.second,
          std::format("highpass={} normalize={}", flags.first, flags.second));
    // P0-3：manifest 必须记录官方 mel 口径（48k：2048/2048/480/128，center=False，fmax=24000）。
    const auto mel_info = read_manifest_mel(summary->manifest_path);
    check("manifest_mel_params",
          mel_info.present && mel_info.n_fft == 2048 && mel_info.hop_length == 480 &&
              mel_info.win_length == 2048 && mel_info.n_mels == 128 && !mel_info.center &&
              std::abs(mel_info.fmin) <= 1e-12 && std::abs(mel_info.fmax - 24000.0) <= 1e-12,
          mel_info.present
              ? std::format("n_fft={} hop={} win={} n_mels={} fmin={:.1f} fmax={:.1f} center={}",
                            mel_info.n_fft, mel_info.hop_length, mel_info.win_length,
                            mel_info.n_mels, mel_info.fmin, mel_info.fmax,
                            static_cast<int>(mel_info.center))
              : std::string{"缺少 mel 节（P0-3 要求）"});
    bool manifest_rms_ok = !entries.empty();
    for (const auto& entry : entries) {
        if (!(entry.rms > 0.0 && entry.rms <= 1.5)) {
            manifest_rms_ok = false;
        }
    }
    check("manifest_rms", manifest_rms_ok,
          entries.empty() ? "no entries" : std::format("rms={:.6f}", entries.front().rms));

    // T-6b：预处理后的整段 48k 波形，用于与每段 audio 比较（同一条预处理路径）。
    auto whole_processed = rvc::train::preprocess_audio(options, wav);
    int64_t audio_offset = 0;
    for (size_t index = 0; index < static_cast<size_t>(summary->segments); ++index) {
        auto sample = rvc::train::load_sample(summary->manifest_path, index);
        if (!sample) {
            ++failures;
            std::printf("[FAIL] %-28s index=%zu %s\n", "load_sample", index,
                        sample.error().c_str());
            continue;
        }
        const auto& hubert = sample->hubert;
        const auto& spec = sample->spec;
        const auto& f0 = sample->f0;
        const auto& pitch = sample->pitch;
        const auto& pitchf = sample->pitchf;
        const int64_t t50 = hubert.size(0);
        const int64_t t100 = spec.size(1);
        const std::string detail = std::format(
            "dur={:.2f}s rms={:.6f} hubert=[{},{}] spec=[{},{}] f0=[{}] pitch=[{}] pitchf=[{}]",
            index < entries.size() ? entries[index].duration : 0.0,
            static_cast<double>(sample->rms), t50, hubert.size(1), spec.size(0), t100,
            f0.size(0), pitch.size(0), pitchf.size(0));
        std::printf("[seg %02zu] %s\n", index, detail.c_str());

        const bool shapes_ok = hubert.dim() == 2 && hubert.size(1) == 768 &&
                               spec.dim() == 2 &&
                               spec.size(0) == (mel_info.present ? mel_info.n_mels : 128) &&
                               t50 * 2 == t100 &&
                               f0.dim() == 1 && f0.size(0) == t100 && pitch.dim() == 1 &&
                               pitch.size(0) == t100 && pitchf.dim() == 1 &&
                               pitchf.size(0) == t100;
        check("sample_shapes", shapes_ok, detail);

        // P0-3：官方 center=False mel 帧数 = floor(N/hop)；C++ 对齐时再与 f0 长度取 min 并截到偶数帧
        // （RMVPE f0 可能比 spec 少 1 帧，偶数截断后再 -1，因此允许 floor-2）。
        const int64_t floor_frames =
            mel_info.present && mel_info.hop_length > 0
                ? sample->audio.numel() / mel_info.hop_length
                : -1;
        check("spec_frames_official",
              floor_frames > 0 && t100 <= floor_frames && t100 >= floor_frames - 2 &&
                  index < entries.size() && entries[index].spec_frames == t100,
              std::format("spec={} floor(N/hop)={} N={} hop={} manifest_spec_frames={}", t100,
                          floor_frames, sample->audio.numel(),
                          mel_info.present ? mel_info.hop_length : -1,
                          index < entries.size() ? entries[index].spec_frames : -1));
        check("sample_dtypes",
              hubert.scalar_type() == torch::kFloat32 && spec.scalar_type() == torch::kFloat32 &&
                  f0.scalar_type() == torch::kFloat32 && pitch.scalar_type() == torch::kInt64 &&
                  pitchf.scalar_type() == torch::kFloat32,
              "float32/float32/float32/int64/float32");
        check("sample_finite",
              tensor_is_finite(hubert) && tensor_is_finite(spec) && tensor_is_finite(f0) &&
                  tensor_is_finite(pitchf),
              "hubert/spec/f0/pitchf finite");
        check("pitch_range",
              pitch.min().item<int64_t>() >= 1 && pitch.max().item<int64_t>() <= 255,
              std::format("pitch=[{},{}]", pitch.min().item<int64_t>(),
                          pitch.max().item<int64_t>()));
        check("f0_positive", f0.min().item<double>() > 0.0,
              std::format("f0_min={:.3f}", f0.min().item<double>()));
        const bool rms_ok = sample->rms > 0.0F && index < entries.size() &&
                            sample->rms == static_cast<float>(entries[index].rms);
        check("sample_rms", rms_ok,
              std::format("sample={:.6f} manifest={:.6f}", static_cast<double>(sample->rms),
                          index < entries.size() ? entries[index].rms : -1.0));

        // ---- T-6b: 48k 波形（GAN real 输入）----
        const double entry_duration = index < entries.size() ? entries[index].duration : 0.0;
        const int64_t expected_audio_samples =
            std::llround(entry_duration * static_cast<double>(options.sample_rate));
        const bool audio_ok = sample->has_audio && sample->audio.dim() == 1 &&
                              sample->audio.scalar_type() == torch::kFloat32 &&
                              sample->audio.numel() > 0 &&
                              sample->audio.numel() == expected_audio_samples;
        check("sample_audio", audio_ok,
              std::format("has_audio={} N={} expected={}", static_cast<int>(sample->has_audio),
                          sample->audio.numel(), expected_audio_samples));
        check("sample_audio_finite", sample->has_audio && tensor_is_finite(sample->audio),
              "audio finite");
        const bool manifest_audio_shape_ok =
            index < entries.size() && entries[index].audio_shape.size() == 1 &&
            entries[index].audio_shape[0] == sample->audio.numel();
        check("manifest_audio_shape", manifest_audio_shape_ok,
              index < entries.size()
                  ? std::format("shape={} N={}",
                                entries[index].audio_shape.empty()
                                    ? std::string{"[]"}
                                    : std::to_string(entries[index].audio_shape.front()),
                                sample->audio.numel())
                  : std::string{"no entry"});
        if (sample->has_audio && whole_processed) {
            const int64_t count = sample->audio.numel();
            bool compare_ok = audio_offset + count <= whole_processed->numel();
            double audio_max_abs = -1.0;
            if (compare_ok) {
                const auto actual = sample->audio.detach().to(torch::kFloat64);
                const auto expected =
                    whole_processed->narrow(0, audio_offset, count).to(torch::kFloat64);
                audio_max_abs = (actual - expected).abs().max().item<double>();
                compare_ok = audio_max_abs == 0.0;  // 同一条预处理路径，应逐位一致
            }
            check("sample_audio_matches_preprocess", compare_ok,
                  std::format("offset={} N={} max_abs={:.3e}", audio_offset, count,
                              audio_max_abs));
            audio_offset += count;
        } else {
            ++failures;
            std::printf("[FAIL] %-28s preprocess_audio 不可用或 has_audio=false\n",
                        "sample_audio_matches_preprocess");
        }
    }

    // ---- M-T6: 与 Python preprocess.py 参考对齐（48Hz 高通 + 峰值归一化后的 48k 音频）----
    {
        const std::string ref_relative =
            "rvc_cpp/out/ref/dataset_preprocess/python_run1_hp_norm_48k.wav";
        const auto ref_path = try_resolve_input(ref_relative);
        const auto& cpp_processed = whole_processed;  // 与每段 audio 同一条预处理路径
        if (!ref_path) {
            ++failures;
            std::printf("[FAIL] %-28s 缺少参考 wav：%s\n", "preprocess_vs_python",
                        ref_relative.c_str());
            std::printf("       请先运行（RVC 仓库根目录，refenv python）：\n");
            std::printf("       rvc_cpp/tools/refenv/.pixi/envs/default/python.exe "
                        "../code/tools/ref/dump_dataset_preprocess_ref.py\n");
        } else if (!cpp_processed) {
            ++failures;
            std::printf("[FAIL] %-28s preprocess_audio: %s\n", "preprocess_vs_python",
                        cpp_processed.error().c_str());
        } else {
            auto ref_audio = rvc::core::load_wav(*ref_path);
            if (!ref_audio) {
                ++failures;
                std::printf("[FAIL] %-28s 读取参考 wav: %s\n", "preprocess_vs_python",
                            ref_audio.error().c_str());
            } else {
                const auto actual = cpp_processed->to(torch::kFloat64);
                const auto expected = ref_audio->samples.detach().to(torch::kFloat64);
                const bool same_size = actual.numel() == expected.numel();
                const double max_abs =
                    same_size ? (actual - expected).abs().max().item<double>()
                              : std::numeric_limits<double>::infinity();
                const double cpp_rms = std::sqrt(actual.pow(2).mean().item<double>());
                std::printf(
                    "[ref] preprocess C++ vs Python: samples=%lld/%lld max_abs=%.6e "
                    "rms_cpp=%.6f rms_ref=%.6f\n",
                    static_cast<long long>(actual.numel()),
                    static_cast<long long>(expected.numel()), max_abs, cpp_rms,
                    std::sqrt(expected.pow(2).mean().item<double>()));
                check("preprocess_vs_python", same_size && max_abs <= 1e-4,
                      std::format("max_abs={:.3e}（tol=1e-4）", max_abs));
                if (!entries.empty()) {
                    check("preprocess_rms_vs_dataset",
                          std::abs(cpp_rms - entries.front().rms) <= 1e-6,
                          std::format("preprocess_rms={:.6f} dataset_rms={:.6f}", cpp_rms,
                                      entries.front().rms));
                }
            }
        }
    }

    // ---- M-T6: highpass=false/normalize=false 与旧行为（原始 48k 单声道）逐位一致 ----
    {
        rvc::train::DatasetOptions raw_options = options;
        raw_options.highpass = false;
        raw_options.normalize = false;
        auto raw_processed = rvc::train::preprocess_audio(raw_options, wav);
        auto raw_loaded = rvc::core::load_wav(rvc::core::utf8_path(wav));
        if (!raw_processed || !raw_loaded) {
            ++failures;
            std::printf("[FAIL] %-28s preprocess/load 失败\n", "nohp_nonorm_equals_raw");
        } else {
            const auto actual = raw_processed->to(torch::kFloat64);
            const auto expected = raw_loaded->samples.detach().to(torch::kFloat64);
            const bool same_size = actual.numel() == expected.numel();
            const double max_abs =
                same_size ? (actual - expected).abs().max().item<double>()
                          : std::numeric_limits<double>::infinity();
            check("nohp_nonorm_equals_raw", same_size && max_abs == 0.0,
                  std::format("samples={} max_abs={:.3e}", actual.numel(), max_abs));

            // 单独开启 normalize：验证 RVC norm_write 公式 y = x/peak*0.675 + 0.25*x
            rvc::train::DatasetOptions norm_options = options;
            norm_options.highpass = false;
            norm_options.normalize = true;
            auto normalized = rvc::train::preprocess_audio(norm_options, wav);
            if (!normalized) {
                ++failures;
                std::printf("[FAIL] %-28s %s\n", "normalize_formula",
                            normalized.error().c_str());
            } else {
                const auto x = raw_loaded->samples.detach().to(torch::kFloat64);
                const double peak = x.abs().max().item<double>();
                const auto formula = (x / peak) * (0.9 * 0.75) + 0.25 * x;
                const auto value = normalized->to(torch::kFloat64);
                const bool same = value.numel() == formula.numel();
                const double diff =
                    same ? (value - formula).abs().max().item<double>()
                         : std::numeric_limits<double>::infinity();
                check("normalize_formula", same && diff <= 1e-6,
                      std::format("peak={:.6f} max_abs={:.3e}", peak, diff));
            }
        }

        // 旧行为数据构建（两个开关全关）：特征仍合法，manifest 记录 false。
        raw_options.dataset_dir = to_utf8(output_base() / rvc::core::utf8_path("train_dataset_raw"));
        raw_options.overwrite = true;
        const auto raw_started = std::chrono::steady_clock::now();
        auto raw_summary = rvc::train::build_dataset(raw_options, progress, log);
        if (!raw_summary) {
            ++failures;
            std::printf("[FAIL] %-28s %s\n", "raw_build", raw_summary.error().c_str());
        } else {
            const auto raw_flags = read_manifest_flags(raw_summary->manifest_path);
            auto raw_sample = rvc::train::load_sample(raw_summary->manifest_path, 0);
            const bool ok = raw_summary->segments >= 1 && !raw_flags.first && !raw_flags.second &&
                            raw_sample && raw_sample->rms > 0.0F &&
                            raw_sample->spec.size(1) == raw_sample->hubert.size(0) * 2;
            check("raw_build", ok,
                  std::format("segments={} flags=({}, {}) rms={:.6f}", raw_summary->segments,
                              raw_flags.first, raw_flags.second,
                              raw_sample ? static_cast<double>(raw_sample->rms) : -1.0));
            std::printf("[summary] raw segments=%d seconds=%.2f build=%.2fs\n",
                        raw_summary->segments, raw_summary->seconds,
                        elapsed_seconds(raw_started));
        }
    }

    // ---- T-6b: 旧 manifest（无 audio_shape）兼容：has_audio=false + 空 audio ----
    if (entries.empty()) {
        ++failures;
        std::printf("[FAIL] %-28s 主数据集没有 manifest 条目\n", "legacy_no_audio");
    } else {
        const auto legacy_dir = output_base() / rvc::core::utf8_path("train_dataset_legacy");
        std::error_code error;
        std::filesystem::create_directories(legacy_dir / rvc::core::utf8_path("feats"), error);
        const auto main_manifest = rvc::core::utf8_path(summary->manifest_path);
        const auto source_feats = main_manifest.parent_path() / rvc::core::utf8_path(entries.front().feats);
        const auto legacy_feats = legacy_dir / rvc::core::utf8_path(entries.front().feats);
        std::filesystem::copy_file(source_feats, legacy_feats,
                                   std::filesystem::copy_options::overwrite_existing, error);
        if (error) {
            ++failures;
            std::printf("[FAIL] %-28s 复制特征文件失败：%s\n", "legacy_no_audio",
                        error.message().c_str());
        } else {
            boost::json::object root;
            root["format"] = boost::json::value("rvc_train_dataset");
            root["version"] = boost::json::value(1);
            root["sample_rate"] = boost::json::value(static_cast<int64_t>(options.sample_rate));
            root["if_f0"] = boost::json::value(options.if_f0);
            root["feature_version"] = boost::json::value(options.version);
            root["hubert_dim"] = boost::json::value(static_cast<int64_t>(768));
            // P0-3：mel 节是 load_sample 的硬性要求（spec 口径），这里只模拟缺少 audio_shape/rms，
            // mel 节从刚构建的 manifest 原样复制。
            {
                std::ifstream built_stream(rvc::core::utf8_path(summary->manifest_path),
                                           std::ios::binary);
                const std::string built_text((std::istreambuf_iterator<char>(built_stream)),
                                             std::istreambuf_iterator<char>());
                const auto built_root = boost::json::parse(built_text).as_object();
                if (const auto* mel = built_root.if_contains("mel"); mel != nullptr) {
                    root["mel"] = *mel;
                }
            }
            boost::json::array legacy_samples;
            boost::json::object item;
            item["feats"] = boost::json::value(entries.front().feats);
            item["src"] = boost::json::value(entries.front().src);
            item["duration"] = boost::json::value(entries.front().duration);
            item["hubert_frames"] = boost::json::value(entries.front().hubert_frames);
            item["spec_frames"] = boost::json::value(entries.front().spec_frames);
            // 注意：不写 audio_shape / rms —— 模拟 M-T6/T-6b 之前的旧 manifest。
            legacy_samples.push_back(boost::json::value(std::move(item)));
            root["samples"] = boost::json::value(std::move(legacy_samples));
            const auto legacy_manifest_path = legacy_dir / "manifest.json";
            std::ofstream stream(legacy_manifest_path, std::ios::binary | std::ios::trunc);
            const std::string text = boost::json::serialize(root);
            stream.write(text.data(), static_cast<std::streamsize>(text.size()));
            stream.close();
            auto legacy_sample = rvc::train::load_sample(to_utf8(legacy_manifest_path), 0);
            check("legacy_no_audio",
                  legacy_sample && !legacy_sample->has_audio &&
                      legacy_sample->audio.numel() == 0,
                  legacy_sample
                      ? std::format("has_audio={} audio_numel={}",
                                    static_cast<int>(legacy_sample->has_audio),
                                    legacy_sample->audio.numel())
                      : legacy_sample.error());

            // P0-3：缺 mel 节的旧数据集（spec 是 center=True/1e-5 旧口径）必须被拒绝，提示重建。
            boost::json::object stale = root;
            stale.erase("mel");
            const auto stale_manifest_path = legacy_dir / "manifest_no_mel.json";
            std::ofstream stale_stream(stale_manifest_path, std::ios::binary | std::ios::trunc);
            const std::string stale_text = boost::json::serialize(stale);
            stale_stream.write(stale_text.data(), static_cast<std::streamsize>(stale_text.size()));
            stale_stream.close();
            auto stale_sample = rvc::train::load_sample(to_utf8(stale_manifest_path), 0);
            check("stale_dataset_rejected",
                  !stale_sample && stale_sample.error().find("mel") != std::string::npos,
                  stale_sample ? "旧数据集竟然加载成功" : stale_sample.error());
        }
    }

    // ---- M-T8: official_slicer 官方预处理对齐（Slicer2 + 每 chunk norm_write）----
    {
        const std::string ref_relative = "rvc_cpp/out/ref/dataset_official/manifest.json";
        const auto ref_manifest_path = try_resolve_input(ref_relative);
        rvc::train::DatasetOptions official = options;
        official.dataset_dir =
            to_utf8(output_base() / rvc::core::utf8_path("train_dataset_official"));
        official.official_slicer = true;
        official.overwrite = true;
        // 官方模式应忽略旧 min/max 段长：故意给非法值，验证仍能构建（用 official_per/overlap/tail）。
        official.min_seconds = 99.0;
        official.max_seconds = 0.5;
        const auto official_started = std::chrono::steady_clock::now();
        auto official_summary = rvc::train::build_dataset(official, progress, log);
        if (!official_summary) {
            ++failures;
            std::printf("[FAIL] %-28s %s\n", "official_build", official_summary.error().c_str());
        } else {
            std::printf("[summary] official segments=%d seconds=%.2f skipped=%d build=%.2fs\n",
                        official_summary->segments, official_summary->seconds,
                        official_summary->skipped, elapsed_seconds(official_started));
            check("official_build_ignores_minmax", official_summary->segments >= 1,
                  std::format("segments={}（min=99/max=0.5 被忽略）", official_summary->segments));
            const auto official_flags =
                read_manifest_official_flags(official_summary->manifest_path);
            check("official_manifest_fields",
                  official_flags.official_slicer &&
                      std::abs(official_flags.per_seconds - 3.7) <= 1e-12 &&
                      std::abs(official_flags.overlap_seconds - 0.3) <= 1e-12 &&
                      std::abs(official_flags.tail_seconds - 4.0) <= 1e-12,
                  std::format("official={} per={:.3f} overlap={:.3f} tail={:.3f}",
                              static_cast<int>(official_flags.official_slicer),
                              official_flags.per_seconds, official_flags.overlap_seconds,
                              official_flags.tail_seconds));
            const auto main_flags = read_manifest_official_flags(summary->manifest_path);
            check("legacy_official_flag_false", !main_flags.official_slicer,
                  "默认路径 manifest official_slicer=false");

            const auto official_entries = read_manifest_entries(official_summary->manifest_path);
            if (!ref_manifest_path) {
                ++failures;
                std::printf("[FAIL] %-28s 缺少 Python 参考：%s\n", "official_vs_python",
                            ref_relative.c_str());
                std::printf("       请先运行（RVC 仓库根目录，refenv python）：\n");
                std::printf("       rvc_cpp/tools/refenv/.pixi/envs/default/python.exe "
                            "../code/tools/ref/dump_dataset_official_ref.py "
                            "--rvc-root .\n");
            } else {
                const auto ref = read_official_ref(*ref_manifest_path);
                if (!ref) {
                    ++failures;
                    std::printf("[FAIL] %-28s 参考 manifest 解析失败：%s\n", "official_vs_python",
                                ref_relative.c_str());
                } else {
                    check("official_ref_params",
                          std::abs(ref->per_seconds - 3.7) <= 1e-12 &&
                              std::abs(ref->overlap_seconds - 0.3) <= 1e-12 &&
                              std::abs(ref->tail_seconds - 4.0) <= 1e-12,
                          std::format("per={:.3f} overlap={:.3f} tail={:.3f}",
                                      ref->per_seconds, ref->overlap_seconds,
                                      ref->tail_seconds));
                    check("official_chunk_count",
                          official_entries.size() == ref->chunks.size(),
                          std::format("cpp={} python={}", official_entries.size(),
                                      ref->chunks.size()));
                    bool sizes_ok = official_entries.size() == ref->chunks.size();
                    bool rms_ok = sizes_ok;
                    bool features_ok = sizes_ok;
                    double max_audio_diff = -1.0;
                    const auto ref_dir = ref_manifest_path->parent_path();
                    const size_t compare_count =
                        std::min(official_entries.size(), ref->chunks.size());
                    for (size_t index = 0; index < compare_count; ++index) {
                        auto sample =
                            rvc::train::load_sample(official_summary->manifest_path, index);
                        const int64_t ref_samples = ref->chunks[index].samples;
                        if (!sample || !sample->has_audio ||
                            sample->audio.numel() != ref_samples) {
                            sizes_ok = false;
                            std::printf("[official] chunk %02zu: C++ audio 缺失或长度不一致"
                                        "（ref=%lld）\n",
                                        index, static_cast<long long>(ref_samples));
                            continue;
                        }
                        if (std::llround(official_entries[index].duration *
                                         static_cast<double>(options.sample_rate)) != ref_samples) {
                            sizes_ok = false;
                        }
                        auto ref_wav = rvc::core::load_wav(
                            ref_dir / rvc::core::utf8_path(ref->chunks[index].wav));
                        if (!ref_wav) {
                            sizes_ok = false;
                            continue;
                        }
                        const auto actual = sample->audio.detach().to(torch::kFloat64);
                        const auto expected = ref_wav->samples.detach().to(torch::kFloat64);
                        const double diff =
                            actual.numel() == expected.numel()
                                ? (actual - expected).abs().max().item<double>()
                                : std::numeric_limits<double>::infinity();
                        max_audio_diff = std::max(max_audio_diff, diff);
                        const double rms_diff = std::abs(static_cast<double>(sample->rms) -
                                                         ref->chunks[index].rms);
                        if (rms_diff > 1e-5) {
                            rms_ok = false;
                        }
                        if (sample->spec.size(1) != sample->hubert.size(0) * 2 ||
                            !tensor_is_finite(sample->spec) ||
                            !tensor_is_finite(sample->hubert) ||
                            !tensor_is_finite(sample->audio)) {
                            features_ok = false;
                        }
                        std::printf("[official] chunk %02zu: N=%lld/%lld dur=%.3fs "
                                    "max_abs=%.3e rms_cpp=%.6f rms_ref=%.6f begin_ref=%lld\n",
                                    index, static_cast<long long>(sample->audio.numel()),
                                    static_cast<long long>(ref_samples),
                                    official_entries[index].duration, diff,
                                    static_cast<double>(sample->rms),
                                    ref->chunks[index].rms,
                                    static_cast<long long>(ref->chunks[index].begin));
                    }
                    check("official_chunks_vs_python", sizes_ok,
                          "chunk 数/采样数/时长与 Python 参考一致");
                    check("official_audio_vs_python",
                          sizes_ok && max_audio_diff >= 0.0 && max_audio_diff <= 1e-4,
                          std::format("max_abs={:.3e}（tol=1e-4）", max_audio_diff));
                    check("official_rms_vs_python", rms_ok, "每 chunk rms 与 Python 差 <=1e-5");
                    check("official_features_valid", features_ok,
                          "每 chunk hubert/spec 对齐且 finite");
                    std::printf("[ref] official: %zu chunks, max_abs=%.6e\n", ref->chunks.size(),
                                max_audio_diff);
                }
            }

            // max_seconds_total 在官方模式下仍然生效。
            rvc::train::DatasetOptions capped = official;
            capped.dataset_dir = to_utf8(
                output_base() / rvc::core::utf8_path("train_dataset_official_capped"));
            capped.max_seconds_total = 5;
            auto capped_summary = rvc::train::build_dataset(capped, progress, log);
            check("official_max_total_cap",
                  capped_summary && capped_summary->segments >= 1 &&
                      capped_summary->segments < official_summary->segments &&
                      capped_summary->seconds <= 5.0 + 3.7,
                  capped_summary
                      ? std::format("capped={} (<{}) seconds={:.2f}",
                                    capped_summary->segments, official_summary->segments,
                                    capped_summary->seconds)
                      : capped_summary.error());
        }
    }

    // ---- 错误路径 ----
    auto duplicate_options = options;
    duplicate_options.overwrite = false;
    auto duplicate = rvc::train::build_dataset(duplicate_options, progress, log);
    check("overwrite_guard", !duplicate, duplicate ? "unexpectedly rebuilt" : duplicate.error());
    auto bad_index = rvc::train::load_sample(summary->manifest_path,
                                             static_cast<size_t>(summary->segments));
    check("load_index_guard", !bad_index, bad_index ? "unexpectedly loaded" : bad_index.error());
    check("sample_count_missing", rvc::train::sample_count("no/such/manifest.json") == 0,
          "missing manifest -> 0");

    // ---- if_f0=false（nono 模型数据）：不加载 RMVPE，f0/pitch/pitchf 为空 ----
    rvc::train::DatasetOptions nof0 = options;
    nof0.dataset_dir = nof0_dir;
    nof0.if_f0 = false;
    nof0.rmvpe_weights.clear();
    nof0.overwrite = true;
    const auto nof0_started = std::chrono::steady_clock::now();
    auto nof0_summary = rvc::train::build_dataset(nof0, progress, log);
    if (!nof0_summary) {
        ++failures;
        std::printf("[FAIL] %-28s %s\n", "build_nof0", nof0_summary.error().c_str());
    } else {
        check("nof0_segments", nof0_summary->segments >= 1,
              std::format("segments={}", nof0_summary->segments));
        auto nof0_sample = rvc::train::load_sample(nof0_summary->manifest_path, 0);
        if (!nof0_sample) {
            ++failures;
            std::printf("[FAIL] %-28s %s\n", "load_nof0", nof0_sample.error().c_str());
        } else {
            check("nof0_empty_pitch",
                  nof0_sample->f0.numel() == 0 && nof0_sample->pitch.numel() == 0 &&
                      nof0_sample->pitchf.numel() == 0,
                  std::format("f0={} pitch={} pitchf={}", nof0_sample->f0.numel(),
                              nof0_sample->pitch.numel(), nof0_sample->pitchf.numel()));
            check("nof0_alignment",
                  nof0_sample->spec.size(1) == nof0_sample->hubert.size(0) * 2,
                  std::format("hubert={} spec={}", nof0_sample->hubert.size(0),
                              nof0_sample->spec.size(1)));
        }
        std::printf("[summary] nof0 segments=%d seconds=%.2f build=%.2fs\n",
                    nof0_summary->segments, nof0_summary->seconds,
                    elapsed_seconds(nof0_started));
    }

    // PM 可用同一数据集入口提取 pitch，资产配置无需 RMVPE 路径。
    {
        auto pm_options = options;
        pm_options.dataset_dir = to_utf8(output_base() / "train_dataset_pm");
        pm_options.f0_method = "pm";
        pm_options.rmvpe_weights.clear();
        const auto pm_summary = rvc::train::build_dataset(pm_options, progress, log);
        check("pm_build_without_rmvpe", pm_summary && pm_summary->segments > 0,
              pm_summary ? std::format("segments={}", pm_summary->segments) : pm_summary.error());
        if (pm_summary && pm_summary->segments > 0) {
            const auto sample = rvc::train::load_sample(pm_summary->manifest_path, 0);
            check("pm_pitch_alignment", sample && sample->f0.numel() == sample->spec.size(1) &&
                      sample->pitch.sizes() == sample->f0.sizes() &&
                      torch::equal(sample->pitchf, sample->f0) && sample->f0.min().item<float>() > 0.0F,
                  sample ? "interpolated F0 on the 100 Hz frame grid" : sample.error());
        }
    }

    // ---- 切段逻辑：max_seconds=4 时 8.34s 应切成 >=2 段，每段 3~4s（低能量点）----
    {
        const auto split_dir = to_utf8(output_base() / rvc::core::utf8_path("train_dataset_split"));
        rvc::train::DatasetOptions split = options;
        split.dataset_dir = split_dir;
        split.min_seconds = 3.0;
        split.max_seconds = 4.0;
        split.overwrite = true;
        const auto split_started = std::chrono::steady_clock::now();
        auto split_summary = rvc::train::build_dataset(split, progress, log);
        if (!split_summary) {
            ++failures;
            std::printf("[FAIL] %-28s %s\n", "build_split", split_summary.error().c_str());
        } else {
            std::printf("[summary] split segments=%d seconds=%.2f skipped=%d build=%.2fs\n",
                        split_summary->segments, split_summary->seconds, split_summary->skipped,
                        elapsed_seconds(split_started));
            check("split_segments_ge_2", split_summary->segments >= 2,
                  std::format("segments={}", split_summary->segments));
            const auto split_entries = read_manifest_entries(split_summary->manifest_path);
            bool durations_ok =
                split_entries.size() == static_cast<size_t>(split_summary->segments);
            for (const auto& entry : split_entries) {
                std::printf("[split] %.2fs hubert=%lld spec=%lld\n", entry.duration,
                            static_cast<long long>(entry.hubert_frames),
                            static_cast<long long>(entry.spec_frames));
                if (!(entry.duration >= 2.9 && entry.duration <= 4.1)) {
                    durations_ok = false;
                }
            }
            check("split_durations", durations_ok,
                  std::format("{} 段，每段约 3~4s", split_entries.size()));
            bool split_alignment = true;
            for (size_t index = 0; index < split_entries.size(); ++index) {
                auto item = rvc::train::load_sample(split_summary->manifest_path, index);
                const int64_t expected_audio = std::llround(
                    split_entries[index].duration * static_cast<double>(options.sample_rate));
                if (!item || item->spec.size(1) != item->hubert.size(0) * 2 ||
                    !tensor_is_finite(item->spec) || !tensor_is_finite(item->hubert) ||
                    !item->has_audio || item->audio.numel() != expected_audio ||
                    !tensor_is_finite(item->audio) ||
                    split_entries[index].audio_shape.size() != 1 ||
                    split_entries[index].audio_shape[0] != item->audio.numel()) {
                    split_alignment = false;
                }
            }
            check("split_alignment", split_alignment,
                  "每段 hubert*2 == spec、audio 长度/有限、manifest audio_shape 一致");

            // max_seconds_total 上限：1 秒 → 首个 3~4s 段之后即停，只产 1 段。
            rvc::train::DatasetOptions capped = split;
            capped.dataset_dir = to_utf8(output_base() / rvc::core::utf8_path("train_dataset_capped"));
            capped.max_seconds_total = 1;
            auto capped_summary = rvc::train::build_dataset(capped, progress, log);
            if (!capped_summary) {
                ++failures;
                std::printf("[FAIL] %-28s %s\n", "build_capped", capped_summary.error().c_str());
            } else {
                std::printf("[summary] capped segments=%d seconds=%.2f\n",
                            capped_summary->segments, capped_summary->seconds);
                check("max_total_cap",
                      capped_summary->segments == 1 &&
                          capped_summary->segments < split_summary->segments,
                      std::format("capped={} uncapped={}", capped_summary->segments,
                                  split_summary->segments));
            }
        }
    }

    // ==========================================================================
    // Wave1 训练数据链对齐：官方产物互操作 / filelist 直训 / 索引特征目录 / 并行等价 / 单说话人目录
    // ==========================================================================

    // ---- A. 官方布局产物 + filelist.txt 互操作（emit_official_layout）----
    std::string official_filelist_path;
    {
        const std::string layout_dir = to_utf8(output_base() / "train_dataset_official_layout");
        std::error_code remove_error;
        std::filesystem::remove_all(rvc::core::utf8_path(layout_dir), remove_error);
        rvc::train::DatasetOptions layout = options;
        layout.dataset_dir = layout_dir;
        layout.official_slicer = true;
        layout.emit_official_layout = true;
        layout.n_process = 2;   // 顺带覆盖并行预处理路径
        layout.overwrite = true;
        layout.max_seconds_total = 0;
        const auto config_template = rvc_root() / "configs/v2/48k.json";
        if (std::filesystem::is_regular_file(config_template)) {
            layout.official_config_template = to_utf8(config_template);
        }
        const auto layout_started = std::chrono::steady_clock::now();
        auto layout_summary = rvc::train::build_dataset(layout, progress, log);
        if (!layout_summary) {
            ++failures;
            std::printf("[FAIL] %-28s %s\n", "official_layout_build",
                        layout_summary.error().c_str());
        } else {
            std::printf("[summary] official_layout segments=%d filelist=%s build=%.2fs\n",
                        layout_summary->segments,
                        layout_summary->official_filelist_path.c_str(),
                        elapsed_seconds(layout_started));
            const auto layout_root = rvc::core::utf8_path(layout_dir);
            official_filelist_path = layout_summary->official_filelist_path;
            check("official_layout_filelist",
                  !official_filelist_path.empty() &&
                      std::filesystem::is_regular_file(rvc::core::utf8_path(official_filelist_path)),
                  official_filelist_path);
            check("official_layout_dirs",
                  std::filesystem::is_directory(layout_root / "0_gt_wavs") &&
                      std::filesystem::is_directory(layout_root / "1_16k_wavs") &&
                      std::filesystem::is_directory(layout_root / "2a_f0") &&
                      std::filesystem::is_directory(layout_root / "2b-f0nsf") &&
                      std::filesystem::is_directory(layout_root / "3_feature768"),
                  "0_gt_wavs/1_16k_wavs/2a_f0/2b-f0nsf/3_feature768");
            auto list = rvc::train::read_official_filelist(official_filelist_path);
            check("official_filelist_parse", list.has_value(),
                  list ? std::string{"ok"} : list.error());
            if (list) {
                // 官方 webui.py:1214-1238：带 f0 记录 5 字段、单说话人无 speaker_name。
                check("official_filelist_fields", list->if_f0 && !list->multispeaker &&
                                                      list->entries.size() ==
                                                          static_cast<size_t>(
                                                              layout_summary->segments),
                      std::format("if_f0={} multispeaker={} entries={}",
                                  list->if_f0 ? 1 : 0, list->multispeaker ? 1 : 0,
                                  list->entries.size()));
                bool paths_exist = true;
                bool sid_zero = true;
                for (const auto& entry : list->entries) {
                    paths_exist = paths_exist &&
                                  std::filesystem::is_regular_file(
                                      rvc::core::utf8_path(entry.wav)) &&
                                  std::filesystem::is_regular_file(
                                      rvc::core::utf8_path(entry.hubert)) &&
                                  std::filesystem::is_regular_file(
                                      rvc::core::utf8_path(entry.f0)) &&
                                  std::filesystem::is_regular_file(
                                      rvc::core::utf8_path(entry.f0nsf));
                    sid_zero = sid_zero && entry.speaker_id == 0;
                }
                check("official_filelist_paths_exist", paths_exist, "wav/hubert/f0/f0nsf 均存在");
                check("official_filelist_sid", sid_zero, "单说话人 sid 全为 0");
                // 官方 npy 读回 == 私有 manifest 特征（har 数值口径互通的关键证据）
                const auto sample_options = rvc::train::make_official_sample_options(48000);
                bool sample_match = true;
                std::string sample_detail;
                for (size_t index = 0; index < list->entries.size(); ++index) {
                    auto official_sample =
                        rvc::train::load_official_sample(*list, index, sample_options);
                    auto private_sample = rvc::train::load_sample(layout_summary->manifest_path,
                                                                  index);
                    if (!official_sample || !private_sample) {
                        sample_match = false;
                        sample_detail = official_sample ? private_sample.error()
                                                        : official_sample.error();
                        break;
                    }
                    const int64_t frames =
                        std::min(official_sample->hubert.size(0), private_sample->hubert.size(0));
                    // 官方产物是「未按训练口径截断」的完整 T50/T100 序列（extract_hubert/f0 原样落盘），
                    // 私有样本按 min(hubert*2, spec) 截断，因此允许官方序列更长，按前缀逐位对比。
                    const int64_t pitch_frames =
                        std::min(official_sample->pitch.numel(), private_sample->pitch.numel());
                    const bool matched =
                        frames > 0 && pitch_frames > 0 &&
                        same_tensor(official_sample->hubert.narrow(0, 0, frames),
                                    private_sample->hubert.narrow(0, 0, frames)) &&
                        same_tensor(official_sample->spec, private_sample->spec) &&
                        same_tensor(official_sample->pitch.narrow(0, 0, pitch_frames),
                                    private_sample->pitch.narrow(0, 0, pitch_frames)) &&
                        same_tensor(official_sample->f0.narrow(0, 0, pitch_frames),
                                    private_sample->f0.narrow(0, 0, pitch_frames)) &&
                        same_tensor(official_sample->audio, private_sample->audio);
                    if (!matched) {
                        sample_match = false;
                        sample_detail = std::format("第 {} 段特征不一致", index);
                        break;
                    }
                }
                check("official_sample_matches_private", sample_match,
                      sample_match ? std::string{"npy/wav 与私有 feats 逐位一致"} : sample_detail);
                // 官方 3_feature*.npy 目录 → FAISS 索引分组（train_index.py:105-119）
                auto groups =
                    rvc::train::load_official_feature_groups(to_utf8(layout_root / "3_feature768"));
                check("official_feature_groups",
                      groups.has_value() && groups->size() == 1 &&
                          !(*groups)[0].speaker_id.has_value(),
                      groups ? std::format("groups={}", groups->size()) : groups.error());
                if (groups) {
                    std::vector<torch::Tensor> private_huberts;
                    std::vector<int64_t> sids;
                    for (size_t index = 0; index < list->entries.size(); ++index) {
                        auto item =
                            rvc::train::load_sample(layout_summary->manifest_path, index);
                        if (!item) continue;
                        private_huberts.push_back(item->hubert.contiguous());
                        sids.push_back(item->speaker_id);
                    }
                    const auto private_groups =
                        rvc::train::group_index_features(private_huberts, sids, true);
                    bool groups_match = !private_groups.empty() && groups->size() == 1 &&
                                        private_groups.size() == 1;
                    if (groups_match) {
                        const auto& official_features = (*groups)[0].features;
                        const auto& private_features = private_groups[0].features;
                        const int64_t rows =
                            std::min(official_features.size(0), private_features.size(0));
                        groups_match = rows > 0 &&
                                       same_tensor(official_features.narrow(0, 0, rows),
                                                   private_features.narrow(0, 0, rows));
                    }
                    check("official_feature_groups_match", groups_match,
                          "3_feature768 npy 拼接 == 私有 manifest hubert 拼接");
                }
                // 官方 filelist 直接训练（TrainOptions.filelist_path 分支）
                const auto official_train_model = output_base() / "official_filelist_model.pth";
                std::error_code train_dir_error;
                std::filesystem::create_directories(official_train_model.parent_path(),
                                                    train_dir_error);
                rvc::train::TrainOptions train_options;
                train_options.filelist_path = official_filelist_path;
                train_options.base_model = to_utf8(resolve_input("assets/weights/f0G48k_infer.pth"));
                train_options.output_model = to_utf8(official_train_model);
                train_options.epochs = 1;
                train_options.batch_size = 1;
                train_options.max_segments = 2;
                train_options.use_gan = false;
                train_options.grad_clip = 0.0;
                train_options.device = torch::kCPU;
                train_options.n_spk = 0;   // Auto：单说话人保持底模 emb_g 行数
                std::vector<std::string> train_logs;
                const auto train_started = std::chrono::steady_clock::now();
                auto trained = rvc::train::train(
                    train_options, nullptr,
                    [&train_logs](int level, const std::string& text) {
                        if (level <= 2) train_logs.push_back(text);
                    });
                if (!trained) {
                    ++failures;
                    std::printf("[FAIL] %-28s %s\n", "official_filelist_train",
                                trained.error().c_str());
                    for (const auto& line : train_logs) {
                        std::printf("        %s\n", line.c_str());
                    }
                } else {
                    check("official_filelist_train",
                          std::filesystem::is_regular_file(
                              rvc::core::utf8_path(train_options.output_model)) &&
                              trained->dataset_source == "official_filelist" &&
                              !trained->multispeaker,
                          std::format("epochs={} steps={} rows={} source={} {:.2f}s",
                                      trained->epochs_done, trained->steps_done,
                                      trained->speaker_rows, trained->dataset_source,
                                      elapsed_seconds(train_started)));
                }
            }
            // config.json（官方 webui.py:1282-1307：复制官方模板；单说话人不写 speaker_info）
            const auto config_path = layout_root / "config.json";
            if (!layout.official_config_template.empty()) {
                bool config_ok = std::filesystem::is_regular_file(config_path);
                if (config_ok) {
                    try {
                        const auto bytes = read_file_bytes(to_utf8(config_path));
                        const std::string text(bytes.begin(), bytes.end());
                        const auto root = boost::json::parse(text).as_object();
                        config_ok = !root.contains("speaker_info") &&
                                    root.at("model").as_object().at("spk_embed_dim")
                                            .to_number<int64_t>() == 109;
                    } catch (const std::exception&) {
                        config_ok = false;
                    }
                }
                check("official_layout_config", config_ok,
                      "config.json 复制官方模板（单说话人无 speaker_info，spk_embed_dim=109）");
            }
        }
    }

    // ---- B. n_process 并行（预处理）与串行产物逐字节一致 ----
    {
        const auto build_with = [&](const std::string& directory, int n_process)
            -> std::optional<rvc::train::DatasetSummary> {
            std::error_code error;
            std::filesystem::remove_all(rvc::core::utf8_path(directory), error);
            rvc::train::DatasetOptions parallel = options;
            parallel.dataset_dir = directory;
            parallel.official_slicer = true;
            parallel.overwrite = true;
            parallel.n_process = n_process;
            auto built = rvc::train::build_dataset(parallel, progress, log);
            if (!built) {
                std::printf("[log0] parallel build(%s) failed: %s\n", directory.c_str(),
                            built.error().c_str());
                return std::nullopt;
            }
            return *built;
        };
        const std::string serial_dir = to_utf8(output_base() / "train_dataset_parallel_serial");
        const std::string parallel_dir = to_utf8(output_base() / "train_dataset_parallel_4");
        auto serial_summary = build_with(serial_dir, 1);
        auto parallel_summary = build_with(parallel_dir, 4);
        bool identical = serial_summary && parallel_summary &&
                         serial_summary->segments == parallel_summary->segments;
        std::string detail = identical
                                 ? std::format("segments={}", serial_summary->segments)
                                 : std::string{"构建失败或段数不同"};
        if (identical) {
            const auto serial_root = rvc::core::utf8_path(serial_dir);
            const auto parallel_root = rvc::core::utf8_path(parallel_dir);
            const auto serial_manifest =
                read_file_bytes(to_utf8(serial_root / "manifest.json"));
            const auto parallel_manifest =
                read_file_bytes(to_utf8(parallel_root / "manifest.json"));
            identical = serial_manifest == parallel_manifest;
            for (size_t index = 0; identical && index < static_cast<size_t>(serial_summary->segments);
                 ++index) {
                const auto name = std::format("feats/segment_{:06d}.bin", index);
                identical = read_file_bytes(to_utf8(serial_root / rvc::core::utf8_path(name))) ==
                            read_file_bytes(to_utf8(parallel_root / rvc::core::utf8_path(name)));
            }
            if (!identical) detail = "manifest 或 feats 不是逐字节一致";
        }
        check("parallel_preprocess_identical", identical, detail);
    }

    // ---- C. 分阶段 F0 / HuBERT 并行与串行产物逐字节一致（官方 CPU 多进程口径）----
    {
        struct StageRun {
            std::string directory;
            int n_process = 1;
        };
        const std::array<StageRun, 2> runs{{
            {to_utf8(output_base() / "train_stage_serial"), 1},
            {to_utf8(output_base() / "train_stage_parallel"), 4},
        }};
        bool stage_ok = true;
        std::string stage_detail;
        std::vector<std::filesystem::path> staged_roots;
        for (const auto& run : runs) {
            std::error_code error;
            std::filesystem::remove_all(rvc::core::utf8_path(run.directory), error);
            rvc::train::DatasetOptions stage_options = options;
            stage_options.dataset_dir = run.directory;
            stage_options.official_slicer = true;
            stage_options.overwrite = true;
            stage_options.n_process = run.n_process;
            stage_options.max_seconds_total = 5;   // 控制测试耗时：约 2 个 chunk
            auto preprocessed =
                rvc::train::run_dataset_stage(stage_options, rvc::train::DatasetStage::Preprocess, log);
            auto pitch = rvc::train::run_dataset_stage(stage_options, rvc::train::DatasetStage::Pitch, log);
            auto hubert = rvc::train::run_dataset_stage(stage_options, rvc::train::DatasetStage::Hubert, log);
            if (!preprocessed || !pitch || !hubert) {
                stage_ok = false;
                stage_detail = !preprocessed ? preprocessed.error()
                                             : (!pitch ? pitch.error() : hubert.error());
                break;
            }
            std::printf("[stage] %s: preprocessed=%d pitch=%d hubert=%d\n",
                        run.directory.c_str(), preprocessed->segments, pitch->segments,
                        hubert->segments);
            staged_roots.push_back(rvc::core::utf8_path(run.directory));
        }
        if (stage_ok && staged_roots.size() == 2) {
            const auto serial_preprocessed =
                read_manifest_entries(to_utf8(staged_roots[0] / "preprocessed" / "manifest.json"));
            const auto parallel_preprocessed =
                read_manifest_entries(to_utf8(staged_roots[1] / "preprocessed" / "manifest.json"));
            stage_ok = serial_preprocessed.size() == parallel_preprocessed.size();
            if (!stage_ok) {
                stage_detail = "预处理的段数不同";
            }
            for (size_t index = 0; stage_ok && index < serial_preprocessed.size(); ++index) {
                const auto name = std::format("segment_{:06d}.bin", index);
                const auto compare = [&](const char* stage) {
                    return read_file_bytes(to_utf8(staged_roots[0] / stage / name)) ==
                           read_file_bytes(to_utf8(staged_roots[1] / stage / name));
                };
                stage_ok = compare("preprocessed/feats") && compare("pitch") && compare("hubert");
                if (!stage_ok) {
                    stage_detail = std::format("第 {} 段暂存特征不是逐字节一致", index);
                }
            }
            if (stage_ok) {
                stage_detail = std::format("{} 段，preprocess/pitch/hubert 全部逐字节一致",
                                           serial_preprocessed.size());
            }
        }
        check("parallel_stages_identical", stage_ok, stage_detail);

        // ---- 分阶段 assemble 产出官方布局 + filelist（assemble-dataset --official-layout 路径）----
        bool assemble_ok = false;
        std::string assemble_detail;
        if (stage_ok && staged_roots.size() == 2) {
            rvc::train::DatasetOptions assemble_options = options;
            assemble_options.dataset_dir = runs[0].directory;
            assemble_options.emit_official_layout = true;
            assemble_options.overwrite = true;
            assemble_options.n_process = 1;
            const auto config_template = rvc_root() / "configs/v2/48k.json";
            if (std::filesystem::is_regular_file(config_template)) {
                assemble_options.official_config_template = to_utf8(config_template);
            }
            auto assembled = rvc::train::run_dataset_stage(
                assemble_options, rvc::train::DatasetStage::Assemble, log);
            if (!assembled) {
                assemble_detail = assembled.error();
            } else if (assembled->official_filelist_path.empty()) {
                assemble_detail = "assemble 未产出 official_filelist_path";
            } else {
                auto list =
                    rvc::train::read_official_filelist(assembled->official_filelist_path);
                bool paths_exist = list.has_value() && !list->entries.empty();
                if (list) {
                    for (const auto& entry : list->entries) {
                        paths_exist = paths_exist &&
                                      std::filesystem::is_regular_file(
                                          rvc::core::utf8_path(entry.wav)) &&
                                      std::filesystem::is_regular_file(
                                          rvc::core::utf8_path(entry.hubert)) &&
                                      std::filesystem::is_regular_file(
                                          rvc::core::utf8_path(entry.f0nsf));
                    }
                }
                assemble_ok = list.has_value() && paths_exist;
                assemble_detail =
                    list ? std::format("{} 条 filelist / 路径存在={}", list->entries.size(),
                                       paths_exist ? 1 : 0)
                         : list.error();
            }
        }
        check("assemble_stage_official_layout", assemble_ok, assemble_detail);
        if (assemble_ok) {
            const auto root = staged_roots[0];
            const auto manifest = root / "dataset" / "manifest.json";
            const auto stamp = to_utf8(root / "dataset" / ".rvc-stage.json");
            const auto original = read_file_bytes(stamp);
            auto combined = options;
            combined.dataset_dir = runs[0].directory;
            combined.publish_snapshot = true;
            combined.overwrite = true;
            combined.max_seconds_total = 5;
            combined.official_slicer = true;
            std::stop_source stop;
            combined.stop = stop.get_token();
            const auto cancelled = rvc::train::build_dataset(combined, {}, [&](int, const std::string& line) {
                if (line.find("加载 HuBERT 模型") != std::string::npos) stop.request_stop();
            });
            check("combined_cancel_leaves_previous_snapshot", !cancelled && stop.stop_requested() &&
                  read_file_bytes(stamp) == original && !std::filesystem::exists(root / "dataset.working"),
                  "一键准备取消后保留上一代数据集");
            combined.stop = {};
            const auto built = rvc::train::build_dataset(combined, {}, {});
            const auto reopened = rvc::train::validate_prepared_dataset(to_utf8(manifest), true);
            check("combined_dataset_snapshot_reopens", built && reopened && read_file_bytes(stamp) != original &&
                  built->segments == reopened->segments, "一键准备成功发布，分步训练入口可重读");
        }
        if (assemble_ok) {
            using rvc::train::DatasetStage;
            const auto root = staged_roots[0];
            const auto prep = root / "preprocessed";
            const auto manifest = to_utf8(root / "dataset" / "manifest.json");
            const auto stamp = to_utf8(prep / ".rvc-stage.json");
            const auto before = read_file_bytes(stamp);
            auto retry = options;
            retry.dataset_dir = runs[0].directory;
            retry.official_slicer = true;
            retry.overwrite = true;
            retry.n_process = 1;
            retry.max_seconds_total = 5;

            {
                const auto reader = rvc::train::validate_prepared_dataset(manifest, true);
                const auto blocked = rvc::train::run_dataset_stage(retry, DatasetStage::Preprocess);
                check("stage_lock_keeps_active_reader", reader && !blocked &&
                      blocked.error().find("正在处理") != std::string::npos, "同目录读取期间拒绝发布");
            }
            auto bad = retry;
            bad.wavs = {to_utf8(root / "missing.wav")};
            const auto failed = rvc::train::run_dataset_stage(bad, DatasetStage::Preprocess);
            check("stage_failed_retry_preserves_previous", !failed && read_file_bytes(stamp) == before,
                  "失败前后的预处理修订号一致");

            std::stop_source stop;
            retry.stop = stop.get_token();
            const auto cancelled = rvc::train::run_dataset_stage(retry, DatasetStage::Preprocess,
                [&](int, const std::string& message) {
                    if (message.find("预处理并行") != std::string::npos) stop.request_stop();
                });
            check("stage_cancelled_retry_preserves_previous", !cancelled && stop.stop_requested() &&
                  read_file_bytes(stamp) == before && !std::filesystem::exists(root / "preprocessed.working"),
                  "处理期间取消，保留产物并清理工作目录");
            retry.stop = {};

            const auto interrupted = root / "preprocessed.working";
            std::filesystem::create_directory(interrupted);
            std::ofstream(interrupted / ".rvc-stage-work", std::ios::binary) << "preprocessed";
            std::filesystem::rename(prep, interrupted / "previous");
            retry.overwrite = false;
            const auto recovered = rvc::train::run_dataset_stage(retry, DatasetStage::Preprocess);
            check("stage_recovers_interrupted_publication", !recovered && read_file_bytes(stamp) == before &&
                  !std::filesystem::exists(interrupted), "恢复移出的上一代产物，保留默认覆盖保护");
            retry.overwrite = true;

            const auto preprocessed = rvc::train::run_dataset_stage(retry, DatasetStage::Preprocess);
            const auto stale_assemble = rvc::train::run_dataset_stage(retry, DatasetStage::Assemble);
            const auto stale_model = rvc::train::validate_prepared_dataset(manifest, true);
            check("stage_rejects_stale_dependencies", preprocessed && read_file_bytes(stamp) != before &&
                  !stale_assemble && stale_assemble.error().find("预处理产物已更新") != std::string::npos &&
                  !stale_model && stale_model.error().find("产物已过期") != std::string::npos, "检测到前序修订变化");

            const auto pitch = rvc::train::run_dataset_stage(retry, DatasetStage::Pitch);
            const auto hubert = rvc::train::run_dataset_stage(retry, DatasetStage::Hubert);
            const auto assembled = rvc::train::run_dataset_stage(retry, DatasetStage::Assemble);
            const auto current = rvc::train::validate_prepared_dataset(manifest, true);
            check("stage_rerun_replaces_all_outputs", preprocessed && pitch && hubert && assembled && current &&
                  current->segments == preprocessed->segments, "同目录重新发布全部四类训练产物");
        }
    }

    // ---- D. 单说话人素材目录（官方 webui.py:2262-2266 input_dir）----
    {
        const auto input_dir = output_base() / "input_dir_wavs";
        std::error_code error;
        std::filesystem::remove_all(input_dir, error);
        std::filesystem::create_directories(input_dir, error);
        std::filesystem::copy_file(rvc::core::utf8_path(wav), input_dir / "a.wav",
                                   std::filesystem::copy_options::overwrite_existing, error);
        std::filesystem::copy_file(rvc::core::utf8_path(wav), input_dir / "b.wav",
                                   std::filesystem::copy_options::overwrite_existing, error);
        const std::string dir_dataset = to_utf8(output_base() / "train_dataset_input_dir");
        std::filesystem::remove_all(rvc::core::utf8_path(dir_dataset), error);
        rvc::train::DatasetOptions dir_options = options;
        dir_options.dataset_dir = dir_dataset;
        dir_options.wavs.clear();
        dir_options.input_dir = to_utf8(input_dir);
        dir_options.input_dir_recursive = false;
        dir_options.n_process = 2;
        dir_options.overwrite = true;
        dir_options.max_seconds = 10.0;
        dir_options.min_seconds = 3.0;
        const auto dir_started = std::chrono::steady_clock::now();
        auto dir_summary = rvc::train::build_dataset(dir_options, progress, log);
        check("input_dir_build",
              dir_summary.has_value() && dir_summary->segments >= 2,
              dir_summary
                  ? std::format("segments={} build={:.2f}s", dir_summary->segments,
                                elapsed_seconds(dir_started))
                  : dir_summary.error());
        // 三选一校验：同时给 wavs + input_dir 必须报错（防止入口歧义）
        rvc::train::DatasetOptions conflict = dir_options;
        conflict.wavs = {wav};
        conflict.dataset_dir = to_utf8(output_base() / "train_dataset_input_dir_conflict");
        auto conflict_result = rvc::train::build_dataset(conflict, progress, log);
        check("input_mode_conflict", !conflict_result,
              conflict_result ? "unexpectedly built" : conflict_result.error());
    }

    // ---- E. 多说话人官方口径：n_spk=0(Auto) -> emb_g 固定 110 行（webui.py:1291-1296）----
    // 说明：多说话人专项测试 rvc_test_train_multispeaker 同样覆盖此项；本波磁盘预算限制下只重建
    // 一个测试 exe（rvc_test_train_dataset），因此把「官方 110 行 + speaker_info + 显式覆盖」的
    // 关键断言也放在这里，保证有可复跑证据。
    {
        const auto speaker_root = output_base() / "multispeaker_root";
        std::error_code error;
        std::filesystem::remove_all(speaker_root, error);
        std::filesystem::create_directories(speaker_root / "Alice_0_1", error);
        std::filesystem::create_directories(speaker_root / "Bob_2_1", error);
        std::filesystem::copy_file(rvc::core::utf8_path(wav), speaker_root / "Alice_0_1" / "a.wav",
                                   std::filesystem::copy_options::overwrite_existing, error);
        std::filesystem::copy_file(rvc::core::utf8_path(wav), speaker_root / "Bob_2_1" / "b.wav",
                                   std::filesystem::copy_options::overwrite_existing, error);
        const std::string ms_dataset = to_utf8(output_base() / "train_dataset_multispeaker");
        std::filesystem::remove_all(rvc::core::utf8_path(ms_dataset), error);
        rvc::train::DatasetOptions ms_options = options;
        ms_options.dataset_dir = ms_dataset;
        ms_options.wavs.clear();
        ms_options.speaker_root = to_utf8(speaker_root);
        ms_options.max_seconds_total = 12;   // 控制耗时：2 个说话人各约 1~2 个 chunk
        ms_options.n_process = 2;
        ms_options.overwrite = true;
        // 多说话人官方布局（6 字段 filelist + spk_embed_dim=110 的 config.json）供 Python 侧独立验收。
        ms_options.emit_official_layout = true;
        {
            const auto config_template = rvc_root() / "configs/v2/48k.json";
            if (std::filesystem::is_regular_file(config_template)) {
                ms_options.official_config_template = to_utf8(config_template);
            }
        }
        auto ms_summary = rvc::train::build_dataset(ms_options, progress, log);
        check("multispeaker_build",
              ms_summary.has_value() && ms_summary->speaker_count == 2 &&
                  ms_summary->segments >= 2,
              ms_summary ? std::format("segments={} speakers={}", ms_summary->segments,
                                       ms_summary->speaker_count)
                         : ms_summary.error());
        if (ms_summary) {
            // 官方多说话人 filelist：6 字段（带 f0），sid ∈ {0,2}，speaker_name 来自目录名。
            auto ms_list = rvc::train::read_official_filelist(ms_summary->official_filelist_path);
            bool ms_list_ok = ms_list.has_value() && ms_list->if_f0 && ms_list->multispeaker &&
                              ms_list->entries.size() ==
                                  static_cast<size_t>(ms_summary->segments);
            std::set<int64_t> ms_sids;
            std::set<std::string> ms_names;
            if (ms_list) {
                for (const auto& entry : ms_list->entries) {
                    ms_sids.insert(entry.speaker_id);
                    ms_names.insert(entry.speaker_name);
                }
            }
            ms_list_ok = ms_list_ok && ms_sids == std::set<int64_t>({0, 2}) &&
                         ms_names == std::set<std::string>({"Alice", "Bob"});
            check("multispeaker_official_filelist", ms_list_ok,
                  ms_list ? std::format("entries={} sids={} names={}",
                                        ms_list->entries.size(), ms_sids.size(),
                                        ms_names.size())
                          : ms_list.error());
        }
        if (ms_summary) {
            const auto ms_model = output_base() / "multispeaker_auto.pth";
            rvc::train::TrainOptions ms_train;
            ms_train.manifest_path = ms_summary->manifest_path;
            ms_train.base_model = to_utf8(resolve_input("assets/weights/f0G48k_infer.pth"));
            ms_train.output_model = to_utf8(ms_model);
            ms_train.epochs = 1;
            ms_train.batch_size = 1;
            ms_train.max_segments = 2;
            ms_train.use_gan = false;
            ms_train.grad_clip = 0.0;
            ms_train.device = torch::kCPU;
            ms_train.n_spk = 0;   // Auto：官方口径多说话人固定 110 行
            std::vector<std::string> ms_logs;
            const auto ms_started = std::chrono::steady_clock::now();
            auto ms_trained =
                rvc::train::train(ms_train, nullptr,
                                  [&ms_logs](int level, const std::string& text) {
                                      if (level <= 3) ms_logs.push_back(text);
                                  });
            check("multispeaker_train_auto", ms_trained.has_value() &&
                                                  ms_trained->multispeaker &&
                                                  ms_trained->speaker_rows ==
                                                      rvc::train::kOfficialSpkEmbedDim,
                  ms_trained ? std::format("rows={} multispeaker={} {:.2f}s",
                                           ms_trained->speaker_rows,
                                           ms_trained->multispeaker ? 1 : 0,
                                           elapsed_seconds(ms_started))
                             : ms_trained.error());
            if (ms_trained) {
                auto checkpoint = rvc::io::load_checkpoint(ms_train.output_model);
                const bool got = checkpoint.has_value();
                check("multispeaker_emb_g_official",
                      got && checkpoint->weight.contains("emb_g.weight") &&
                          checkpoint->weight.at("emb_g.weight").size(0) ==
                              rvc::train::kOfficialSpkEmbedDim,
                      got ? std::format("emb_g rows={}",
                                        checkpoint->weight.at("emb_g.weight").size(0))
                          : std::string{"checkpoint 读取失败"});
                check("multispeaker_config_dim_official",
                      got && checkpoint->config.size() == 18 &&
                          checkpoint->config[15].as_int() ==
                              rvc::train::kOfficialSpkEmbedDim,
                      got ? std::format("config[-3]={}", checkpoint->config[15].as_int())
                          : std::string{"n/a"});
                if (got) {
                    const auto speakers =
                        rvc::io::parse_speaker_info(*checkpoint,
                                                    rvc::train::kOfficialSpkEmbedDim);
                    check("multispeaker_speaker_info", speakers.size() == 2 &&
                                                          speakers[0].id == 0 &&
                                                          speakers[0].name == "Alice" &&
                                                          speakers[1].id == 2 &&
                                                          speakers[1].name == "Bob",
                          std::format("{} 个声明", speakers.size()));
                }
            }
        }
    }

    if (failures != 0) {
        std::printf("[FAIL] rvc_test_train_dataset: %d 项失败\n", failures);
        return 1;
    }
    std::printf("[PASS] rvc_test_train_dataset: 全部通过\n");
    return 0;
}
