#include "cli/separate.hpp"

#include "rvc/pipeline/separation.hpp"
#include "rvc/io/audio_encoder.hpp"

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <print>
#include <stdexcept>
#include <string_view>

namespace {

namespace fs = std::filesystem;
namespace io = rvc::io;

fs::path path_from(std::string_view value) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(value.data()), value.size()));
}

int integer(std::string_view text, const std::string& flag, int lo, int hi) {
    int value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < lo || value > hi) {
        throw std::invalid_argument("参数无效: " + flag);
    }
    return value;
}

void usage() {
    std::println("rvc_cli separate --input <文件/目录> --out-dir <目录> --model <.ckpt/.th> [--config <YAML>]");
    std::println("        多个音频文件可重复传入 --input。");
    std::println("        或使用 --preset <ID> [--models-dir <目录>]。可指定 --vocal-out 和 --instrument-out。");
    std::println("        [--device cpu|cuda[:N]|dml[:N]] [--format wav|flac|mp3|m4a] [--bitrate 320]");
    std::println("        [--overlap-size 176400] [--batch-size 1] [--stem-batch-size 1]");
    std::println("        HyperACE: [--mask-mode no_segm|segm_only|full]");
    std::println("        Demucs / Conv-TasNet: [--split true|false] [--overlap 0.25] [--shifts 0]");
    for (const auto& preset : rvc::pipeline::separation_presets()) std::println("        {}", preset.id);
}

} // namespace

int run_separate_cli(std::span<const std::string> arguments, bool pymss_config) {
    try {
        rvc::pipeline::SeparationRequest request;
        request.pymss_config=pymss_config;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            const auto& key = arguments[i];
            if (key == "--help" || key == "-h") {
                usage();
                return 0;
            }
            if (key == "--tta") { request.tta = true; continue; }
            if (key == "--save-as-folder") { request.save_as_folder = true; continue; }
            if (++i >= arguments.size()) throw std::invalid_argument("参数缺少值: " + key);
            const auto& value = arguments[i];
            if (key == "--input") request.inputs.push_back(path_from(value));
            else if (key == "--out-dir") request.output = path_from(value);
            else if (key == "--vocal-out") request.primary = path_from(value);
            else if (key == "--instrument-out") request.secondary = path_from(value);
            else if (key == "--model") request.weights = path_from(value);
            else if (key == "--config") request.config = path_from(value);
            else if (key == "--models-dir") request.models = path_from(value);
            else if (key == "--preset") request.preset_id = value;
            else if (key == "--device") request.device = value;
            else if (key == "--device-id") request.cuda_device_ids.push_back(integer(value, key, 0, 127));
            else if (key == "--chunk-size") request.chunk_samples = integer(value, key, 1, 2'000'000);
            else if (key == "--mask-mode") request.mask_mode = value;
            else if (key == "--cuda-attention-backend") request.cuda_attention_backend = value;
            else if (key == "--model-dtype") request.model_dtype = value;
            else if (key == "--vr-param") {
                const auto split = value.find('=');
                if (split == value.npos || !request.vr.set(value.substr(0,split),value.substr(split+1),request.tta))
                    throw std::invalid_argument("Unsupported inference parameter " + value);
            }
            else if (key == "--overlap") request.legacy.overlap = rvc::models::parse_demix_overlap(value);
            else if (key == "--shifts") request.legacy.shifts = integer(value, key, 0, std::numeric_limits<int>::max());
            else if (key == "--split") {
                if (value != "true" && value != "false") throw std::invalid_argument("--split 需要 true 或 false");
                request.legacy.split = value == "true";
            }
            else if (key == "--normalize" || key == "--standardize") {
                if (value != "true" && value != "false")
                    throw std::invalid_argument(key + " 需要 true 或 false");
                if (key == "--normalize") request.normalize_outputs = value == "true";
                else request.standardize = value == "true";
            }
            else if (key == "--overlap-size") request.overlap = integer(value, key, 0, 2'000'000);
            else if (key == "--batch-size") request.batch = integer(value, key, 1, 32);
            else if (key == "--stem-batch-size")
                request.stem_batch_size = integer(value, key, std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
            else if (key == "--bitrate") request.bitrate = integer(value, key, 32, 1024);
            else if (key == "--wav-bit-depth" && value == "FLOAT") request.wav_bits = 32;
            else if (key == "--wav-bit-depth" && value == "PCM_16") request.wav_bits = 16;
            else if (key == "--wav-bit-depth" && value == "PCM_24") request.wav_bits = 24;
            else if (key == "--flac-bit-depth" && value == "PCM_16") request.flac_bits = 16;
            else if (key == "--flac-bit-depth" && value == "PCM_24") request.flac_bits = 24;
            else if (key == "--format") {
                const auto parsed = io::parse_audio_format(value);
                if (!parsed) throw std::invalid_argument("格式需要 wav、flac、mp3 或 m4a");
                request.format = *parsed;
            } else throw std::invalid_argument("未知分离参数: " + key);
        }
        if (request.inputs.size() == 1) {
            request.input = std::move(request.inputs.front());
            request.inputs.clear();
        }
        const auto result = rvc::pipeline::separate_audio(request, {}, [](const auto& event) {
            if (!event.message.empty()) std::println(event.error ? stderr : stdout, "{}", event.message);
        });
        std::println("分离完成 {} / {} 个文件", result.completed, result.total);
        return result.failed ? 1 : 0;
    } catch (const std::invalid_argument& error) {
        std::println(stderr, "参数无效: {}", error.what());
        return 2;
    } catch (const std::exception& error) {
        std::println(stderr, "分离失败: {}", error.what());
        return 1;
    }
}
