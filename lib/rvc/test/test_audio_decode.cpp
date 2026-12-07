// test_audio_decode.cpp —— 多格式输入解码验证（WAV 原路径 + Media Foundation）。
//
// A. WAV 原路径回归：对参考目录里的 .wav，load_audio() 必须与 load_wav() **逐位一致**。
// B. 解码器级对拍：非 WAV（flac/mp3/m4a…）解出 float32 与独立解码器（PyAV/ffmpeg，通过
//    tools/ref/dump_decode_reference.py 生成的 <name>.ref.f32）比较：
//      - 无损（flac/wav）：帧数一致 + 逐位一致（max_abs == 0）；
//      - 有损（mp3/m4a）：报告 0 延迟 SNR 与最佳对齐 SNR（编码器 delay/decoder priming 不同，
//        对齐后 SNR 才是有意义的解码保真度指标），断言最佳对齐 SNR ≥ 20 dB。
// C. 错误路径：不存在的文件 / 损坏文件 / MF 不支持的容器 → 可读错误（含路径与建议）。
//
// 参考目录：环境变量 RVC_DECODE_REF_DIR，默认 out/tmp/rvc_decode_refs（不存在则只跑 A/C 的自造用例）。
// 诊断：rvc_test_audio_decode --dump-f32 <in> <out.f32> / --dump-wav <in> <out.wav>
//       （把解码结果原样导出，供端到端等价性对拍使用；--dump-wav 用普通 PCM16 量化，不做峰值归一化）。

#include "rvc/core/audio.hpp"

#include "test_util.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

std::vector<float> read_f32_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const std::streamsize bytes = stream.tellg();
    stream.seekg(0);
    std::vector<float> values(static_cast<std::size_t>(bytes / 4));
    if (!values.empty()) {
        stream.read(reinterpret_cast<char*>(values.data()), bytes);
    }
    return values;
}

void write_f32_file(const std::filesystem::path& path, const torch::Tensor& tensor) {
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(cpu.data_ptr<float>()),
                 static_cast<std::streamsize>(cpu.numel() * sizeof(float)));
}

/// 最小 WAV 写出（PCM16 单声道）——仅测试用；量化 = round(x*32768) 裁剪到 [-32768,32767]，
/// 不做任何峰值归一化（与 MF PCM16 解码值可逆，便于"解码 → 写 WAV → 原路径"等价性对拍）。
bool write_wav_plain_pcm16(const std::filesystem::path& path, const torch::Tensor& tensor, int sample_rate) {
    const auto cpu = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const int64_t count = cpu.numel();
    std::vector<int16_t> pcm(static_cast<std::size_t>(count));
    const auto* data = cpu.data_ptr<float>();
    for (int64_t i = 0; i < count; ++i) {
        const double value = std::round(static_cast<double>(data[i]) * 32768.0);
        pcm[static_cast<std::size_t>(i)] =
            static_cast<int16_t>(std::clamp(value, -32768.0, 32767.0));
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        return false;
    }
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    auto write_u16 = [&stream](uint16_t value) { stream.write(reinterpret_cast<const char*>(&value), 2); };
    auto write_u32 = [&stream](uint32_t value) { stream.write(reinterpret_cast<const char*>(&value), 4); };
    stream.write("RIFF", 4);
    write_u32(riff_size);
    stream.write("WAVE", 4);
    stream.write("fmt ", 4);
    write_u32(16);
    write_u16(1);  // PCM
    write_u16(1);  // mono
    write_u32(static_cast<uint32_t>(sample_rate));
    write_u32(static_cast<uint32_t>(sample_rate * 2));
    write_u16(2);
    write_u16(16);
    stream.write("data", 4);
    write_u32(data_bytes);
    stream.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
    return static_cast<bool>(stream);
}

double snr_db(const std::vector<float>& reference, const std::vector<float>& actual, size_t offset) {
    double signal = 0.0;
    double noise = 0.0;
    const size_t count = reference.size() - offset;
    for (size_t i = 0; i < count; ++i) {
        const double r = reference[i];
        const double a = actual[i + offset];
        signal += r * r;
        const double diff = a - r;
        noise += diff * diff;
    }
    if (noise <= 0.0) {
        return 999.0;
    }
    return 10.0 * std::log10(std::max(signal, 1e-30) / noise);
}

struct AlignmentResult {
    int64_t offset = 0;   // actual 相对 reference 的起始偏移（actual[offset + i] ↔ reference[i]）
    double snr = 0.0;
};

/// 在 ±max_offset 内搜索使 SNR 最大的偏移。
AlignmentResult best_alignment(const std::vector<float>& reference, const std::vector<float>& actual,
                               int64_t max_offset) {
    AlignmentResult best;
    best.snr = -1e9;
    if (actual.empty() || reference.empty()) {
        return best;
    }
    const int64_t limit = std::min<int64_t>(max_offset, static_cast<int64_t>(actual.size()) - 1);
    for (int64_t offset = 0; offset <= limit; ++offset) {
        const int64_t count = std::min<int64_t>(reference.size(), static_cast<int64_t>(actual.size()) - offset);
        if (count < 1024) {
            break;
        }
        double signal = 0.0;
        double noise = 0.0;
        for (int64_t i = 0; i < count; ++i) {
            const double r = reference[static_cast<size_t>(i)];
            const double a = actual[static_cast<size_t>(offset + i)];
            signal += r * r;
            const double diff = a - r;
            noise += diff * diff;
        }
        const double value = noise <= 1e-30 ? 999.0 : 10.0 * std::log10(std::max(signal, 1e-30) / noise);
        if (value > best.snr) {
            best.snr = value;
            best.offset = offset;
        }
    }
    return best;
}

std::string lower_ext(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

int run_dump(int argc, char** argv) {
    if (argc < 4) {
        std::printf("用法：rvc_test_audio_decode --dump-f32 <in> <out.f32> | --dump-wav <in> <out.wav>\n");
        return 2;
    }
    const std::string mode = argv[1];
    const std::filesystem::path input = std::filesystem::path(argv[2]);
    const std::filesystem::path output = std::filesystem::path(argv[3]);
    auto decoded = rvc::core::load_audio(input);
    if (!decoded) {
        std::printf("[FAIL] decode: %s\n", decoded.error().c_str());
        return 1;
    }
    if (mode == "--dump-f32") {
        write_f32_file(output, decoded->samples);
    } else {
        if (!write_wav_plain_pcm16(output, decoded->samples, decoded->sample_rate)) {
            std::printf("[FAIL] write wav: %s\n", output.string().c_str());
            return 1;
        }
    }
    std::printf("[ok] %s -> %s（%d Hz，%lld 采样）\n", input.string().c_str(), output.string().c_str(),
                decoded->sample_rate, static_cast<long long>(decoded->samples.numel()));
    return 0;
}

/// A + B：参考目录对拍。
void run_reference_checks(const std::filesystem::path& dir, rvc::test::Report& report) {
    const auto index_path = dir / "index.json";
    if (!std::filesystem::is_regular_file(index_path)) {
        std::printf("[SKIP] 参考目录不存在（%s）：跳过解码对拍。\n", dir.string().c_str());
        std::printf("       生成：python code/lib/rvc/tools/ref/dump_decode_reference.py --out %s\n",
                    dir.string().c_str());
        return;
    }
    const auto root = boost::json::parse(read_text_file(index_path.string())).as_object();
    const auto& cases = root.at("cases").as_array();
    std::printf("[decode] 参考对拍：%s（%zu 个用例，MF=%s）\n", dir.string().c_str(), cases.size(),
                rvc::core::media_foundation_available() ? "可用" : "不可用");
    for (const auto& item : cases) {
        const auto& entry = item.as_object();
        const std::string name(entry.at("name").as_string());
        const std::filesystem::path file = dir / std::string(entry.at("file").as_string());
        const std::filesystem::path ref_path = dir / std::string(entry.at("ref").as_string());
        const bool exact = entry.at("exact").as_bool();
        const std::string ext = lower_ext(file.string());

        auto decoded = rvc::core::load_audio(file);
        if (!decoded) {
            report.check_condition("decode/" + name + "/load", false);
            std::printf("        %s\n", decoded.error().c_str());
            continue;
        }
        if (ext == ".wav" || ext == ".wave") {
            // A. WAV 原路径回归：load_audio 与 load_wav 必须逐位一致。
            auto via_wav = rvc::core::load_wav(file);
            if (!via_wav) {
                report.check_condition("decode/" + name + "/load_wav", false);
                continue;
            }
            report.check_condition("decode/" + name + "/wav_path_identical",
                                   via_wav->sample_rate == decoded->sample_rate &&
                                       torch::equal(via_wav->samples, decoded->samples));
        }
        const std::vector<float> reference = read_f32_file(ref_path);
        std::vector<float> actual = rvc::core::to_vector(decoded->samples);
        report.check_condition("decode/" + name + "/exists", !reference.empty());
        if (reference.empty()) {
            continue;
        }
        if (exact) {
            report.check_condition("decode/" + name + "/frames", actual.size() == reference.size());
            double max_abs = 0.0;
            const size_t count = std::min(actual.size(), reference.size());
            for (size_t i = 0; i < count; ++i) {
                max_abs = std::max(max_abs, static_cast<double>(std::fabs(actual[i] - reference[i])));
            }
            report.check_condition("decode/" + name + "/bit_exact", max_abs == 0.0);
            std::printf("        %-16s exact  frames=%zu/%zu max_abs=%.3e\n", name.c_str(), actual.size(),
                        reference.size(), max_abs);
        } else {
            const double zero_lag = actual.size() == reference.size()
                                        ? snr_db(reference, actual, 0)
                                        : -999.0;
            const AlignmentResult aligned = best_alignment(reference, actual, 6000);
            report.check_condition("decode/" + name + "/aligned_snr", aligned.snr >= 20.0);
            std::printf("        %-16s lossy  frames=%zu/%zu zero_lag_snr=%.1f dB  "
                        "best_snr=%.1f dB @offset=%lld\n",
                        name.c_str(), actual.size(), reference.size(), zero_lag, aligned.snr,
                        static_cast<long long>(aligned.offset));
        }
    }
}

/// C. 错误路径：必须返回可读错误（含路径/原因/建议），不能崩溃。
void run_error_checks(rvc::test::Report& report) {
    const auto missing = std::filesystem::path("out/tmp/rvc_decode_refs/__not_exists__.mp3");
    auto missing_result = rvc::core::load_audio(missing);
    report.check_condition("error/missing_file", !missing_result.has_value() &&
                                                    missing_result.error().find("__not_exists__.mp3") !=
                                                        std::string::npos);

    // 损坏的 mp3：写 64 字节垃圾（非 RIFF），MF 应报"无法打开/不支持/损坏"。
    const auto broken = std::filesystem::path("out/tmp/rvc_decode_refs/__broken__.mp3");
    std::filesystem::create_directories(broken.parent_path());
    {
        std::ofstream stream(broken, std::ios::binary);
        const char junk[96] = "this is not a real mp3 file, just garbage bytes for the decoder error test!!";
        stream.write(junk, sizeof(junk));
    }
    auto broken_result = rvc::core::load_audio(broken);
    report.check_condition("error/broken_file", !broken_result.has_value());
    if (!broken_result.has_value()) {
        std::printf("        broken.mp3 → %s\n", broken_result.error().c_str());
        report.check_condition("error/broken_message_readable",
                               broken_result.error().size() > 20);
    }
    std::filesystem::remove(broken);

    // 不存在的扩展名也不影响 WAV 原路径：假的 .wav 应直接走 WAV 读取器并报 "not a RIFF/WAVE"。
    const auto fake_wav = std::filesystem::path("out/tmp/rvc_decode_refs/__fake__.wav");
    {
        std::ofstream stream(fake_wav, std::ios::binary);
        stream.write("junk", 4);
    }
    auto fake_result = rvc::core::load_audio(fake_wav);
    report.check_condition("error/fake_wav_uses_wav_reader",
                           !fake_result.has_value() &&
                               (fake_result.error().find("RIFF/WAVE") != std::string::npos ||
                                fake_result.error().find("failed to load WAV") != std::string::npos));
    std::filesystem::remove(fake_wav);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 4 && (std::string(argv[1]) == "--dump-f32" || std::string(argv[1]) == "--dump-wav")) {
        return run_dump(argc, argv);
    }
    rvc::test::Report report;
    std::printf("[decode] 多格式输入解码验证（MF=%s）\n", rvc::core::media_foundation_available() ? "可用" : "不可用");
    std::filesystem::path reference_dir = "out/tmp/rvc_decode_refs";
    if (const char* env = std::getenv("RVC_DECODE_REF_DIR"); env != nullptr && *env != '\0') {
        reference_dir = env;
    }
    run_reference_checks(reference_dir, report);
    run_error_checks(report);
    std::printf("[decode] failures=%d\n", report.failures());
    return report.exit_code();
}
