#include "lib/training/synthesis/gsv/common/train/s2_data.hpp"

#include <torch/torch.h>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <vector>

#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "frontend/frontend.hpp"
#include "model/compare.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"
#include "pipeline/infer_support.hpp"
#include "lib/training/synthesis/gsv/common/train/official_data.hpp"

namespace gsv::train {
namespace {

constexpr std::int64_t kMels = 100;
constexpr std::int64_t kSpecBins = 1025;  // 2048/2+1（y/ref_enc 用，与版本无关）
constexpr std::int64_t kSpecNfft = 2048;
constexpr std::int64_t kSpecHop = 640;
constexpr std::int64_t kSpecWin = 2048;

HMODULE spectral_backend() {
    static const auto path = core::executable_dir() / L"media" / L"gsv_mkl_fft.dll";
    static const auto module = LoadLibraryExW(path.c_str(), nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    return module;
}

// 官方 module/mel_processing.py::spectrogram_torch 的等价实现
//   pad reflect((n_fft-hop)/2) -> stft(center=False, hann, onesided) -> sqrt(sum|X|^2 + 1e-8)
torch::Tensor spectrogram(const torch::Tensor& wav, std::int64_t n_fft, std::int64_t hop, std::int64_t win) {
    const std::int64_t pad = (n_fft - hop) / 2;
    torch::Tensor padded;
    if (pad > 0) {
        padded = torch::nn::functional::pad(wav.unsqueeze(1),
                                            torch::nn::functional::PadFuncOptions({pad, pad}).mode(torch::kReflect));
        padded = padded.squeeze(1);
    } else {
        padded = wav;
    }
    using FrameFft = int (*)(const float*, float*, long, long, long);
    static const auto fft = spectral_backend() ?
        reinterpret_cast<FrameFft>(GetProcAddress(spectral_backend(),"gsv_spectrogram")) : nullptr;
    if (fft && padded.device().is_cpu() && win == n_fft && padded.size(0) == 1 && padded.size(1) >= n_fft) {
        const auto frames = (padded.size(1) - n_fft) / hop + 1;
        if (frames > std::numeric_limits<long>::max()) throw std::length_error("频谱帧数超过 MKL 范围");
        const auto audio = padded.contiguous();
        auto magnitude = torch::empty({frames,n_fft/2+1},audio.options());
        const int code = fft(audio.data_ptr<float>(),magnitude.data_ptr<float>(),
                             static_cast<long>(n_fft),static_cast<long>(hop),static_cast<long>(frames));
        if (code) throw std::runtime_error(std::format("MKL 频谱计算失败 ({})",code));
        return magnitude.transpose(0,1);
    }
    const auto window = torch::hann_window(win, /*periodic=*/true, wav.options());
    const auto spec = torch::stft(padded, n_fft, hop, win, window, /*normalized=*/false,
                                 /*onesided=*/true, /*return_complex=*/true);
    // 逐位对齐官方 mel_processing.py：spec.pow(2).sum(-1) 即 re^2+im^2。
    // 注意不能用 abs().pow(2)（= (sqrt(re^2+im^2))^2，多一次 sqrt->square 舍入，
    // 在 |spec| 较大处会产生 1~2 ULP 的差异）。
    const torch::Tensor power = torch::view_as_real(spec).pow(2).sum(-1);
    return (power + 1e-8).sqrt().squeeze(0);
}

// 官方 module/mel_processing.py::spec_to_mel_torch 的等价实现
//   mel = matmul(mel_basis, |STFT|)；mel_basis = librosa.filters.mel(...)
torch::Tensor spec_to_mel(const torch::Tensor& mel_basis, const torch::Tensor& spec) {
    using LogMel = void (*)(const float*, const float*, float*, int, int, int);
    static const auto log_mel = spectral_backend() ?
        reinterpret_cast<LogMel>(GetProcAddress(spectral_backend(),"gsv_log_mel")) : nullptr;
    if (log_mel && spec.device().is_cpu()) {
        const auto spectrum = spec.transpose(0,1).contiguous();
        const auto basis = mel_basis.contiguous();
        auto mel = torch::empty({basis.size(0),spec.size(1)},basis.options());
        log_mel(basis.data_ptr<float>(),spectrum.data_ptr<float>(),mel.data_ptr<float>(),
                static_cast<int>(basis.size(0)),static_cast<int>(spec.size(0)),static_cast<int>(spec.size(1)));
        return mel;
    }
    return torch::log(torch::clamp(mel_basis.matmul(spec), 1e-5));
}

// module/data_utils.py::norm_spec：(x - (-12)) / (2 - (-12)) * 2 - 1
torch::Tensor norm_spec(const torch::Tensor& mel) {
    constexpr double kMin = -12.0;
    constexpr double kMax = 2.0;
    return (mel - kMin) / (kMax - kMin) * 2.0 - 1.0;
}

struct Entry {
    std::string name;
    std::string text;
    std::string wav16k;
    std::string wav24k;
    std::string wav32k;
};

std::vector<Entry> read_manifest(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 manifest: " + gsv::utf8::to_utf8(path));
    }
    std::vector<Entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        if (parts.size() < 5) continue;
        entries.push_back({parts[0], parts[1], parts[2], parts[3], parts[4]});
    }
    return entries;
}

torch::Tensor load_mel_basis(const std::filesystem::path& path, std::int64_t bins) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("无法读取 mel basis: " + gsv::utf8::to_utf8(path));
    }
    const std::streamsize bytes = in.tellg();
    const std::streamsize expected = static_cast<std::streamsize>(kMels * bins * 4);
    if (bytes != expected) {
        throw std::runtime_error("mel basis 大小异常: " + std::to_string(static_cast<long long>(bytes)) +
                                 " bytes（profile 期望 " + std::to_string(static_cast<long long>(expected)) +
                                 " = 100x" + std::to_string(bins) + "x4，请用 mel basis 与 profile 匹配的 bin）");
    }
    std::vector<float> buffer(static_cast<std::size_t>(kMels * bins));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(buffer.data()), bytes);
    torch::Tensor basis = torch::from_blob(buffer.data(), {kMels, bins}, torch::kFloat32).clone();
    if (basis.dim() != 2 || basis.size(0) != kMels || basis.size(1) != bins) {
        throw std::runtime_error("mel basis 形状异常: " + gsv::model::shape_string(basis));
    }
    return basis;
}

// ssl 与 y 长度对齐：官方 TextAudioSpeakerLoaderV4:620-623 用 replicate 右补 1
//（实测 HuBERT 帧数总比 32k/640 谱少 1 帧）；这里补齐到 y 长度，ssl 多出来时截断并告警。
torch::Tensor align_ssl_to_spec(const torch::Tensor& ssl, std::int64_t spec_len, const std::string& name) {
    const std::int64_t ssl_len = ssl.size(2);
    if (ssl_len == spec_len) return ssl;
    if (ssl_len < spec_len) {
        const std::int64_t diff = spec_len - ssl_len;
        return torch::nn::functional::pad(ssl, torch::nn::functional::PadFuncOptions({0, diff}).mode(torch::kReplicate));
    }
    gsv::log::warn("{}: ssl 帧数 {} > 谱帧数 {}，按谱长度截断（官方实现只处理 ssl 少 1 帧的情形）", name, ssl_len,
                   spec_len);
    return ssl.narrow(2, 0, spec_len).contiguous();
}

struct BuiltSample {
    torch::Tensor ssl;   // [1,768,T] fp32
    torch::Tensor spec;  // [1,1025,T] fp32
    torch::Tensor mel;   // [1,100,Tm] fp32 norm_spec
    torch::Tensor text;  // [L] int64
    std::int64_t spec_len = 0;
    std::int64_t mel_len = 0;
};

// 由 ssl + 谱 wav + mel wav + 音素 id 组装一条样本（exp-dir 与 manifest 两条路径共用）
//   wav32：32k 波形，用于 y = |STFT(2048/640/2048)|（ref_enc 输入，与版本无关）
//   mel_audio：mel 用波形——v4 profile 就是同一个 32k 波形（TextAudioSpeakerLoaderV4 口径），
//              v3 profile 是 24k 波形（官方 V3 loader 用 load_audio(file,24000)）
BuiltSample assemble_sample(torch::Tensor ssl, const torch::Tensor& wav32, const torch::Tensor& mel_audio,
                            const std::vector<std::int64_t>& phone_ids, const torch::Tensor& mel_basis,
    const S2MelConfig& mel_cfg, const std::string& name, bool official_v5 = false) {
    if (ssl.dim() != 3 || ssl.size(0) != 1 || ssl.size(1) != 768) {
        throw std::runtime_error("ssl 形状异常（期望 [1,768,T]）: " + gsv::model::shape_string(ssl));
    }
    ssl = ssl.to(torch::kFloat32);
    const torch::Tensor spec = spectrogram(wav32, kSpecNfft, kSpecHop, kSpecWin).to(torch::kCPU);  // [1025,T]
    const torch::Tensor mel_spec = spectrogram(mel_audio, mel_cfg.n_fft, mel_cfg.hop, mel_cfg.win).to(torch::kCPU);
    torch::Tensor mel = norm_spec(spec_to_mel(mel_basis, mel_spec)).to(torch::kCPU);  // [100,Tm]

    if (spec.size(0) != kSpecBins || mel.size(0) != kMels) {
        throw std::runtime_error("特征形状异常: y=" + gsv::model::shape_string(spec) + " mel=" + gsv::model::shape_string(mel));
    }
    ssl = ssl.to(torch::kCPU);
    if (official_v5 && ssl.size(2) != spec.size(1))
        ssl = torch::nn::functional::pad(ssl, torch::nn::functional::PadFuncOptions({0,1}).mode(torch::kReplicate));
    else if (!official_v5)
        ssl = align_ssl_to_spec(ssl, spec.size(1), name);

    BuiltSample sample;
    sample.ssl = ssl.contiguous();                                    // [1,768,T]
    sample.spec = spec.unsqueeze(0).contiguous();                     // [1,1025,T]
    sample.mel = mel.unsqueeze(0).contiguous();                       // [1,100,Tm]
    sample.text = torch::from_blob(const_cast<std::int64_t*>(phone_ids.data()),
                                   {static_cast<std::int64_t>(phone_ids.size())},
                                   torch::TensorOptions().dtype(torch::kLong))
                      .clone();
    sample.spec_len = spec.size(1);
    sample.mel_len = mel.size(1);
    if (phone_ids.empty()) throw std::runtime_error("音素序列为空");
    return sample;
}

// 官方 V4 loader 的时长过滤：size_bytes / sampling_rate / 2（TextAudioSpeakerLoaderV4:580-593）
double wav_file_duration(const std::filesystem::path& path, double sample_rate) {
    const std::uintmax_t bytes = file_size_quiet(path);
    return static_cast<double>(bytes) / sample_rate / 2.0;
}

}  // namespace

// ---------------------------------------------------------------------------
// mel 口径表
// ---------------------------------------------------------------------------

const S2MelConfig& s2_mel_config(S2MelProfile profile) {
    static const S2MelConfig kV4{32000, 1280, 320, 1280, 100, 0.0, 0.0};
    static const S2MelConfig kV3{24000, 1024, 256, 1024, 100, 0.0, 0.0};
    return profile == S2MelProfile::v4_32k ? kV4 : kV3;
}

const char* s2_mel_profile_name(S2MelProfile profile) {
    return profile == S2MelProfile::v4_32k ? "v4-32k-1280/320-100mel"
                                           : "v3-24k-1024/256-100mel";
}

std::optional<S2MelProfile> parse_s2_mel_profile(std::string_view text) {
    if (text == "v4") return S2MelProfile::v4_32k;
    if (text == "v3") return S2MelProfile::v3_24k;
    return std::nullopt;
}

std::int64_t s2_mel_bins(S2MelProfile profile) { return s2_mel_config(profile).n_fft / 2 + 1; }

const char* s2_mel_basis_filename(S2MelProfile profile) {
    return profile == S2MelProfile::v4_32k ? "mel_basis_v4_32000_1280_100.bin"
                                           : "mel_basis_v3_24000_1024_100.bin";
}

// ---------------------------------------------------------------------------
// S2 特征构建
// ---------------------------------------------------------------------------

int run_s2_build_data(const S2DataOptions& requested, const TrainingControl& control) {
    auto options = requested;
    options.exp_dir = core::clean_input_path(options.exp_dir);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    gsv::model::initialize();
    const S2MelConfig mel_cfg = s2_mel_config(options.profile);
    const std::int64_t bins = s2_mel_bins(options.profile);

    torch::Tensor mel_basis;
    try {
        mel_basis = load_mel_basis(options.mel_basis, bins);
    } catch (const std::exception& error) {
        gsv::log::error("{}", error.what());
        return 1;
    }
    gsv::log::plain("== S2 训练特征（profile={}，mel={}Hz，basis={}）==", s2_mel_profile_name(options.profile),
                    static_cast<double>(mel_cfg.sample_rate) / static_cast<double>(mel_cfg.hop),
                    gsv::utf8::to_utf8(options.mel_basis));
    std::filesystem::create_directories(options.out_dir);

    std::vector<std::string> index_lines;
    std::vector<torch::Tensor> tensors;
    std::size_t ok = 0;
    std::size_t failed = 0;
    core::Stopwatch timer;

    if (!options.exp_dir.empty()) {
        warn_dataset_contents(options.exp_dir);
        // ------------------ A) 官方预处理产物入口（与 TextAudioSpeakerLoaderV4 同口径）------------------
        gsv::log::plain("数据源：官方预处理产物 exp_dir={}（2-name2text / 4-cnhubert / 5-wav32k）",
                        gsv::utf8::to_utf8(options.exp_dir));
        if (options.profile != S2MelProfile::v4_32k) {
            gsv::log::error("--exp-dir 官方产物只支持 v4/32k mel（5-wav32k 是 32 kHz；v3 需要 32k->24k 重采样，C++ 侧未实现）");
            return 1;
        }
        std::string symbol_error;
        const std::optional<SymbolTable> symbols_opt = SymbolTable::load(options.data_dir / "symbols.bin", &symbol_error);
        if (!symbols_opt.has_value()) {
            gsv::log::error("symbols.bin 加载失败: {}（--data-dir 应指向 out/models/frontend）", symbol_error);
            return 1;
        }
        const SymbolTable& symbols = *symbols_opt;
        std::vector<Name2TextEntry> text_entries;
        try {
            text_entries = read_name2text(options.exp_dir / "2-name2text.txt");
        } catch (const std::exception& error) {
            gsv::log::error("{}", error.what());
            return 1;
        }
        if (text_entries.empty()) {
            gsv::log::error("2-name2text.txt 为空（官方 1-get-text.py 未产出？）");
            return 1;
        }
        const std::filesystem::path hubert_dir = options.exp_dir / "4-cnhubert";
        const std::filesystem::path wav32_dir = options.exp_dir / "5-wav32k";
        std::size_t filtered = 0;
        std::size_t missing = 0;
        std::vector<Name2TextEntry> usable;
        usable.reserve(text_entries.size());
        // The source phoneme dictionary keeps the last row for each filename.
        std::unordered_map<std::string,const Name2TextEntry*> latest;
        for (const auto& entry : text_entries) latest[entry.name] = &entry;
        std::size_t intersection = 0;
        for (const Name2TextEntry& entry : text_entries) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            if (latest.at(entry.name) != &entry) continue;
            // 注意：entry.name 是 UTF-8；fs::path 的窄字符串构造按 ANSI 解释，必须走 utf8::to_path
            const std::filesystem::path hubert_path = hubert_dir / gsv::utf8::to_path(entry.name + ".pt");
            const std::filesystem::path wav_path = wav32_dir / gsv::utf8::to_path(entry.name);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(hubert_path,ec) || !std::filesystem::is_regular_file(wav_path,ec)) {
                ++missing;
                gsv::log::warn("{}: 缺 4-cnhubert 或 5-wav32k，跳过", entry.name);
                continue;
            }
            ++intersection;
            const double duration = wav_file_duration(wav_path, static_cast<double>(mel_cfg.sample_rate));
            if (duration == 0.0 || duration <= options.min_sec || duration >= options.max_sec) {
                ++filtered;
                continue;
            }
            usable.push_back(entry);
        }
        gsv::log::plain("官方产物样本：{} 条可用（缺文件 {}，时长过滤 {}；过滤区间 ({:.1f}s, {:.1f}s)）",
                        usable.size(), missing, filtered, options.min_sec, options.max_sec);
        if (usable.empty()) {
            gsv::log::error("官方预处理产物没有可用样本");
            return 1;
        }
        const auto repeat = intersection < 100 ? std::max<std::size_t>(2,100 / intersection) : 1;
        for (std::size_t i = 0; i < usable.size(); ++i) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            control.notify({.stage = TrainingStage::Features, .batch = i + 1, .batches = usable.size()});
            const Name2TextEntry& entry = usable[i];
            std::vector<std::int64_t> phone_ids;
            std::string error;
            if (!symbols.map_phones(entry.phones,&phone_ids,&error) || phone_ids.empty()) {
                ++failed;
                gsv::log::warn("跳过 {}：音素无效 {}",entry.name,error);
                continue;
            }
            const auto wav = wav32_dir / gsv::utf8::to_path(entry.name);
            BuiltSample sample;
            try {
                std::int64_t sr = 0;
                const torch::Tensor wav32 = pipeline::load_wav_1n(wav,&sr,"5-wav32k");
                if (sr != 32000) {
                    throw std::runtime_error("5-wav32k 采样率不是 32000: " + std::to_string(sr));
                }
                torch::Tensor ssl = load_tensor_utf8(hubert_dir / gsv::utf8::to_path(entry.name + ".pt"));
                if (ssl.dim() == 2) ssl = ssl.unsqueeze(0);
                sample = assemble_sample(std::move(ssl),wav32,wav32,phone_ids,mel_basis,mel_cfg,entry.name,true);
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& error) {
                gsv::log::warn("{}: 读取音频或 SSL 失败，采用 V5 零样本：{}",entry.name,error.what());
                sample = {torch::zeros({1,768,96}),torch::zeros({1,1025,96}),torch::zeros({1,100,192}),
                          torch::tensor({phone_ids.back()},torch::kLong),96,192};
            }
            tensors.insert(tensors.end(),{sample.ssl,sample.spec,sample.mel,sample.text});
            const int val_flag = options.val_every > 0 && i % static_cast<std::size_t>(options.val_every) == 0;
            index_lines.push_back(std::format("{}\t{}\t{}\t{}\t{}\t{}\t{}",entry.name,val_flag,
                sample.spec_len,sample.mel_len,sample.text.numel(),repeat,file_size_quiet(wav)/(2*kSpecHop)));
            ++ok;
            gsv::log::info("[{}/{}] {}: T={} Tm={} text={}",i+1,usable.size(),entry.name,sample.spec_len,
                           sample.mel_len,sample.text.numel());
            if ((i + 1) % 20 == 0) {
                gsv::log::plain("进度 {}/{}（成功 {}，失败 {}，{:.1f}s）", i + 1, usable.size(), ok, failed, timer.elapsed());
            }
        }
    } else {
        // ------------------ B) manifest fallback ------------------
        if (options.manifest.empty()) {
            gsv::log::error("--train-s2-data 需要 --exp-dir（官方产物）或 --manifest（fallback）");
            return 1;
        }
        gsv::log::plain("数据源：manifest={}（fallback；v4 profile 只用 wav16k/wav32k，v3 额外用 wav24k）",
                        gsv::utf8::to_utf8(options.manifest));
        const std::vector<Entry> entries = read_manifest(options.manifest);
        if (entries.empty()) {
            gsv::log::error("manifest 为空");
            return 1;
        }
        const torch::Device device = options.cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        if (options.cuda && !torch::cuda::is_available()) {
            gsv::log::error("请求 CUDA，但当前驱动/显卡不可用");
            return 1;
        }
        frontend::Options frontend_options;
        frontend_options.data_dir = options.data_dir;
        frontend::Frontend text_frontend;
        if (auto error = frontend::Frontend::create(std::move(frontend_options), &text_frontend)) {
            gsv::log::error("前端加载失败: {} ({})", error->message, error->code);
            return 1;
        }
        gsv::model::ScriptModule ssl = gsv::model::ScriptModule::load(options.base_models / "ssl.pt");
        gsv::model::ScriptModule bert = gsv::model::ScriptModule::load(options.base_models / "bert.pt");
        ssl.module().to(device);
        std::size_t filtered = 0;
        std::size_t usable = 0;
        for (const Entry& entry : entries) {
            const double duration =
                wav_file_duration(gsv::utf8::to_path(entry.wav32k), static_cast<double>(mel_cfg.sample_rate));
            if (duration == 0.0 || duration <= options.min_sec || duration >= options.max_sec) {
                ++filtered;
                continue;
            }
            ++usable;
        }
        gsv::log::plain("manifest 样本：{} 条可用（时长过滤 {}；区间 ({:.1f}s, {:.1f}s)）", usable, filtered,
                        options.min_sec, options.max_sec);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            const Entry& entry = entries[i];
            const double duration =
                wav_file_duration(gsv::utf8::to_path(entry.wav32k), static_cast<double>(mel_cfg.sample_rate));
            if (duration == 0.0 || duration <= options.min_sec || duration >= options.max_sec) {
                gsv::log::warn("[{}/{}] 跳过 {}: 时长 {:.2f}s 不在 ({:.1f}, {:.1f})", i + 1, entries.size(), entry.name,
                               duration, options.min_sec, options.max_sec);
                continue;
            }
            try {
                std::int64_t sr = 0;
                torch::Tensor wav32 = pipeline::load_wav_1n(gsv::utf8::to_path(entry.wav32k), &sr, "32k 音频");
                if (sr != 32000) throw std::runtime_error("32k wav 采样率错误: " + std::to_string(sr));
                sr = 0;
                torch::Tensor wav16 = pipeline::load_wav_1n(gsv::utf8::to_path(entry.wav16k), &sr, "16k 音频");
                if (sr != 16000) throw std::runtime_error("16k wav 采样率错误: " + std::to_string(sr));

                // v3 profile：mel 必须来自 24k 波形（官方 TextAudioSpeakerLoaderV3::get_audio 用
                // load_audio(filename, 24000)）；v4 profile 的 mel 与 y 同源（32k）。
                torch::Tensor mel_audio = wav32;
                if (options.profile == S2MelProfile::v3_24k) {
                    sr = 0;
                    mel_audio = pipeline::load_wav_1n(gsv::utf8::to_path(entry.wav24k), &sr, "24k 音频");
                    if (sr != 24000) throw std::runtime_error("24k wav 采样率错误: " + std::to_string(sr));
                }

                torch::Tensor ssl_feature = ssl.forward({wav16.to(device)}).to(torch::kCPU);  // [1,768,T]

                frontend::Chunk chunk;
                if (auto error = text_frontend.process(entry.text, frontend::Lang::zh, &chunk)) {
                    throw std::runtime_error("文本前端失败: " + error->message);
                }
                const pipeline::TextFeature feature = pipeline::build_text_feature(chunk, bert);
                std::vector<std::int64_t> phone_ids(feature.phones.numel());
                std::memcpy(phone_ids.data(), feature.phones.data_ptr(), phone_ids.size() * sizeof(std::int64_t));

                BuiltSample sample = assemble_sample(std::move(ssl_feature), wav32, mel_audio, phone_ids, mel_basis,
                                                     mel_cfg, entry.name);
                tensors.push_back(sample.ssl);
                tensors.push_back(sample.spec);
                tensors.push_back(sample.mel);
                tensors.push_back(sample.text);
                const int val_flag =
                    (options.val_every > 0 && i % static_cast<std::size_t>(options.val_every) == 0) ? 1 : 0;
                index_lines.push_back(entry.name + "\t" + std::to_string(val_flag) + "\t" +
                                      std::to_string(sample.spec_len) + "\t" + std::to_string(sample.mel_len) + "\t" +
                                      std::to_string(sample.text.numel()));
                ++ok;
                gsv::log::info("[{}/{}] {}: T={} Tm={} text={}", i + 1, entries.size(), entry.name, sample.spec_len,
                               sample.mel_len, sample.text.numel());
            } catch (const std::exception& error) {
                ++failed;
                gsv::log::warn("[{}/{}] 跳过 {}: {}", i + 1, entries.size(), entry.name, error.what());
            }
            if ((i + 1) % 10 == 0) {
                gsv::log::plain("进度 {}/{}（成功 {}，失败 {}，{:.1f}s）", i + 1, entries.size(), ok, failed, timer.elapsed());
            }
        }
    }

    if (control.stop.stop_requested()) return kTrainingCancelled;
    if (ok == 0) {
        gsv::log::error("没有可用样本");
        return 1;
    }
    const std::filesystem::path features_path = options.out_dir / "features.pt";
    try {
        save_tensor_list_utf8(tensors, features_path);
    } catch (const std::exception& error) {
        gsv::log::error("保存 features.pt 失败: {}", error.what());
        return 1;
    }
    {
        std::ofstream out(options.out_dir / "index.tsv", std::ios::binary);
        for (const std::string& line : index_lines) out << line << "\n";
    }
    gsv::log::plain("== S2 特征完成：{} 条（失败 {}），{}（{:.1f} MB），{:.1f}s ==", ok, failed,
                    gsv::utf8::to_utf8(features_path),
                    static_cast<double>(file_size_quiet(features_path)) / 1048576.0, timer.elapsed());
    return 0;
}

// ---------------------------------------------------------------------------
// 对拍 dump：spec / mel 中间量（Python 侧官方 mel_processing 逐元素比较）
// ---------------------------------------------------------------------------

int run_s2_parity_dump(const S2ParityDumpOptions& options) {
    gsv::model::initialize();
    const S2MelConfig mel_cfg = s2_mel_config(options.profile);
    const std::int64_t bins = s2_mel_bins(options.profile);
    try {
        const torch::Tensor basis = load_mel_basis(options.mel_basis, bins);
        std::int64_t sr = 0;
        const torch::Tensor wav = pipeline::load_wav_1n(options.wav, &sr, "对拍 wav");
        if (sr != 32000) {
            gsv::log::error("对拍 wav 必须是 32000 Hz（官方 5-wav32k / TextAudioSpeakerLoaderV4 口径），实际 {}", sr);
            return 1;
        }
        const torch::Tensor spec = spectrogram(wav, kSpecNfft, kSpecHop, kSpecWin).to(torch::kCPU);  // [1025,T]
        const torch::Tensor spec_mel = spectrogram(wav, mel_cfg.n_fft, mel_cfg.hop, mel_cfg.win).to(torch::kCPU);
        const torch::Tensor mel_log = spec_to_mel(basis, spec_mel).to(torch::kCPU);  // log 压缩后
        const torch::Tensor mel_norm = norm_spec(mel_log).to(torch::kCPU);           // 训练输入域
        std::vector<torch::Tensor> tensors = {spec.contiguous(), spec_mel.contiguous(), mel_log.contiguous(),
                                              mel_norm.contiguous()};
        save_tensor_list_utf8(tensors, options.out);
        gsv::log::plain("== S2 对拍 dump（profile={}）==", s2_mel_profile_name(options.profile));
        gsv::log::info("wav={} @ {} Hz（{:.3f}s）", gsv::utf8::to_utf8(options.wav), sr,
                       static_cast<double>(wav.size(1)) / static_cast<double>(sr));
        gsv::log::info("spec   [1025,{}]  （32k/2048/640/2048，{:.1f}Hz）", spec.size(1),
                       static_cast<double>(sr) / static_cast<double>(kSpecHop));
        gsv::log::info("mel    [100,{}]   （{}，{:.1f}Hz，hop={}）", mel_norm.size(1), s2_mel_profile_name(options.profile),
                       static_cast<double>(mel_cfg.sample_rate) / static_cast<double>(mel_cfg.hop), mel_cfg.hop);
        gsv::log::ok("dump -> {}", gsv::utf8::to_utf8(options.out));
        return 0;
    } catch (const std::exception& error) {
        gsv::log::error("对拍 dump 失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
