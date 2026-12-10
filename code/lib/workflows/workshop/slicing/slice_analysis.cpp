#include "lib/workflows/workshop/slicing/slice_analysis.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "lib/audio/codec/audio_source.h"
#include "lib/audio/codec/wav_io.h"
#include "lib/inference/service/enhancement/enhancement.h"
#include <ctime>
#include <stdexcept>

import voc.inference.whisper;

namespace voc::slice_analysis {
namespace {
std::string first_audio_file(const std::string &dir) {
    for (const auto &entry : list_directory(dir)) {
        if (entry.directory)
            continue;
        const std::string ext = path_extension(entry.name);
        if (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".m4a")
            return entry.path;
    }
    return {};
}
} // namespace

std::string preprocess(const PreprocessRequest &request, std::stop_token token, const Progress &set_phase) {
    const auto &[media, role, output_root, denoise_weights, do_uvr, do_denoise, uvr_weight, uvr_name,
                 uvr_device_value, denoise_device_value, transcript] = request;
    const std::string stamp = std::to_string(static_cast<long long>(std::time(nullptr)));
    const std::string temp_root = path_join(path_join(output_root, ".workbench_tmp"), role + "_" + stamp);
    std::error_code ec;
    std::filesystem::create_directories(to_path(temp_root), ec);
    if (ec) {
        throw std::runtime_error("无法创建预处理临时目录：" + temp_root);
    }
    std::string current = media;
    if (do_uvr) {
        if (uvr_weight.empty() || !path_exists(uvr_weight)) {
            throw std::runtime_error("UVR 权重不存在：" + uvr_weight);
        }
        const std::string vocal_dir = path_join(temp_root, "uvr_vocal");
        std::filesystem::create_directories(to_path(vocal_dir), ec);
        gsv::train::UvrOptions options;
        options.inputs.push_back(to_path(current));
        options.weights = to_path(uvr_weight);
        options.vocal_dir = to_path(vocal_dir);
        options.format = "wav";
        options.bitrate = 192;
        options.aggression = 10;
        set_phase("人声分离中：" + uvr_name);
        const auto progress = [&set_phase](const gsv::train::AudioBatchProgress &event) {
            if (!event.file.empty())
                set_phase("人声分离中：" + wide_to_utf8(event.file.filename().wstring()));
        };
        auto run_uvr_on = [&](const std::string &device) {
            options.device = device;
            return inference::separate(options, token, progress);
        };
        gsv::train::AudioBatchResult result;
        try {
            result = run_uvr_on(uvr_device_value);
            if (uvr_device_value == "auto" && (result.outputs == 0 || result.failed > 0)) {
                set_phase("人声分离：GPU 不可用，回退 CPU");
                result = run_uvr_on("cpu");
            }
        } catch (const std::exception &) {
            if (uvr_device_value != "auto")
                throw;
            set_phase("人声分离：GPU 不可用，回退 CPU");
            result = run_uvr_on("cpu");
        }
        if (token.stop_requested()) {
            throw std::runtime_error("已取消人声分离");
        }
        if (result.outputs == 0 || result.failed > 0) {
            throw std::runtime_error("人声分离失败（输出 0 轨）");
        }
        current = first_audio_file(vocal_dir);
        if (current.empty()) {
            throw std::runtime_error("人声分离完成但没有找到输出音轨：" + vocal_dir);
        }
    }
    if (do_denoise) {
        if (token.stop_requested()) {
            throw std::runtime_error("已取消降噪");
        }
        const std::string denoise_dir = path_join(temp_root, "denoise");
        std::filesystem::create_directories(to_path(denoise_dir), ec);
        gsv::train::DenoiseOptions options;
        options.inputs.push_back(to_path(current));
        options.output = to_path(denoise_dir);
        options.weights = to_path(denoise_weights);
        set_phase("降噪中");
        const auto progress = [&set_phase](const gsv::train::AudioBatchProgress &event) {
            if (!event.file.empty())
                set_phase("降噪中：" + wide_to_utf8(event.file.filename().wstring()));
        };
        auto run_denoise_on = [&](const std::string &device) {
            options.device = device;
            return inference::denoise(options, token, progress);
        };
        gsv::train::AudioBatchResult result;
        try {
            result = run_denoise_on(denoise_device_value);
            if (denoise_device_value == "auto" && (result.outputs == 0 || result.failed > 0)) {
                set_phase("降噪：GPU 不可用，回退 CPU");
                result = run_denoise_on("cpu");
            }
        } catch (const std::exception &) {
            if (denoise_device_value != "auto")
                throw;
            set_phase("降噪：GPU 不可用，回退 CPU");
            result = run_denoise_on("cpu");
        }
        if (token.stop_requested()) {
            throw std::runtime_error("已取消降噪");
        }
        if (result.outputs == 0 || result.failed > 0) {
            throw std::runtime_error("降噪失败（输出 0 个文件）");
        }
        current = first_audio_file(denoise_dir);
        if (current.empty()) {
            throw std::runtime_error("降噪完成但没有找到输出音频：" + denoise_dir);
        }
    }
    set_phase("预处理：转换 24 kHz 编辑音频");
    vocsp::AudioBuffer buffer = vocsp::decode_audio(current, SliceProject::kEditRate);
    if (buffer.empty()) {
        throw std::runtime_error("预处理输出无法解码：" + current);
    }
    const std::string final_path = path_join(temp_root, "preprocessed.wav");
    vocsp::write_wav(final_path, buffer.mono, SliceProject::kEditRate);
    if (!transcript.empty()) {
        const auto role_dir = to_path(temp_root) / "raw" / to_path(role);
        std::filesystem::create_directories(role_dir);
        const auto base = role_dir / to_path(role);
        std::filesystem::copy_file(to_path(final_path), base.wstring() + L".wav",
                                   std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy_file(to_path(transcript), base.wstring() + L".txt",
                                   std::filesystem::copy_options::overwrite_existing);
    }
    return final_path;
}

std::vector<SliceCut> transcribe(const SliceSamples &pcm, const std::string &model, bool use_gpu,
                                 std::stop_token token, const Progress &set_phase) {
    std::string error;
    auto asr = vocsp::WhisperSession::open({.model_path = model,
        .device = use_gpu ? vocsp::WhisperDevice::Auto : vocsp::WhisperDevice::Cpu}, error);
    if (!asr) {
        throw std::runtime_error("加载 ASR 模型失败：" + error);
    }
    set_phase("ASR 识别中");
    vocsp::AudioBuffer buffer;
    buffer.sample_rate = SliceProject::kEditRate;
    buffer.mono = pcm.mono;
    vocsp::resample_sinc(buffer, 16000);
    vocsp::AsrResult result;
    vocsp::WhisperDecodeOptions options;
    options.beam_size = 1;
    options.token_timestamps = true;
    options.stop = token;
    if (!asr->transcribe(buffer.mono, "zh", result, error, options)) {
        throw std::runtime_error("ASR 转写失败：" + error);
    }
    set_phase("整理 ASR 文本");
    std::vector<SliceCut> cuts;
    std::string line;
    double start = 0.0;
    double end = 0.0;
    auto flush = [&] {
        if (line.empty() || end <= start) {
            line.clear();
            return;
        }
        SliceCut cut;
        cut.start = start;
        cut.end = end;
        cut.text = line;
        cut.language = result.language.empty() ? "zh" : result.language;
        cut.confidence = 0.80;
        cuts.push_back(std::move(cut));
        line.clear();
    };
    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        if (token.stop_requested()) {
            throw std::runtime_error("已取消 ASR");
        }
        std::string piece = result.tokens[i].text;
        while (!piece.empty() && (piece.front() == ' ' || piece.front() == '\t' || piece.front() == '\n'))
            piece.erase(piece.begin());
        while (!piece.empty() && (piece.back() == ' ' || piece.back() == '\t' || piece.back() == '\n'))
            piece.pop_back();
        if (piece.empty())
            continue;
        if (line.empty())
            start = result.tokens[i].start;
        end = result.tokens[i].end;
        line += piece;
        const bool sentence_end =
            piece.find("。") != std::string::npos || piece.find("！") != std::string::npos ||
            piece.find("？") != std::string::npos || piece.find('!') != std::string::npos ||
            piece.find('?') != std::string::npos || piece.find('.') != std::string::npos;
        // 无文本 ASR-only 路径：Whisper token 常常没有标点；优先用较长停顿切句，
        // 超过 6s 的段再强制切开，避免 0.18s 把词间停顿切碎成 20+ 段。
        const bool gap = i + 1 < result.tokens.size() && result.tokens[i + 1].start - end > 0.45;
        const bool too_long = end - start > 6.0;
        if (sentence_end || gap || too_long)
            flush();
    }
    flush();
    if (cuts.empty()) {
        throw std::runtime_error("ASR 没有识别到可用文本");
    }
    return cuts;
}
} // namespace voc::slice_analysis
