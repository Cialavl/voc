#include <ctime>
import std;
import voc.audio.codec;
import voc.inference.service.enhancement.denoise;
import voc.inference.service.enhancement.enhancement;
import voc.workflows.workshop.slicing;

import voc.inference.whisper;
import voc.inference.service.asr_auxiliary;
import voc.inference.service.whisper.asr_cache;
import voc.foundation.paths;
import voc.foundation.text;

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

std::string find_transcript(const std::string& dir, const std::string& media, const std::string& role,
                            std::string& error) {
    error.clear();
    for (const auto& name : {path_stem(media), role}) {
        const auto file = path_join(dir, name + ".txt");
        if (path_exists(file) && !is_directory(file)) return file;
    }
    std::string only;
    for (const auto& entry : list_directory(dir)) {
        if (entry.directory || path_extension(entry.name) != ".txt") continue;
        if (!only.empty()) {
            error = "有多个台词文件，请将对应原文命名为 " + path_stem(media) + ".txt";
            return {};
        }
        only = entry.path;
    }
    return only;
}

std::string preprocess(const PreprocessRequest &request, std::stop_token token, const Progress &set_phase) {
    const auto &[media, role, output_root, denoise_weights, do_uvr, do_denoise, uvr_weight, uvr_name,
                 uvr_device_value, denoise_device_value] = request;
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
        options.device = uvr_device_value;
        set_phase("人声分离中：" + uvr_name);
        const auto progress = [&set_phase](const gsv::train::AudioBatchProgress &event) {
            if (!event.file.empty())
                set_phase("人声分离中：" + wide_to_utf8(event.file.filename().wstring()));
        };
        // R10：设备解析（模型种类 → 具体设备）与「仅自动模式回退」由增强服务完成，
        // 工作流不再把 "auto" 原样交给模型，也不再把任意异常都归为「GPU 不可用」。
        inference::EnhancementExecution execution;
        gsv::train::AudioBatchResult result;
        try {
            result = inference::separate(options, token, progress, &execution);
        } catch (const std::invalid_argument &error) {
            // 参数/权重错误：不重试、不归因于设备。
            throw std::invalid_argument("人声分离参数错误：" + std::string(error.what()));
        } catch (const std::exception &error) {
            if (token.stop_requested())
                throw std::runtime_error("已取消人声分离");
            throw std::runtime_error(std::format("人声分离失败（设备 {}）：{}",
                execution.device.empty() ? options.device : execution.device, error.what()));
        }
        if (execution.fallback)
            set_phase("人声分离：已回退 " + execution.device + "（" + execution.fallback_reason + "）");
        if (token.stop_requested()) {
            throw std::runtime_error("已取消人声分离");
        }
        if (result.outputs == 0 || result.failed > 0) {
            throw std::runtime_error(std::format("人声分离失败（设备 {}：输出 {} 轨，失败 {} 个）",
                execution.device.empty() ? options.device : execution.device, result.outputs, result.failed));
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
        options.device = denoise_device_value;
        set_phase("降噪中");
        const auto progress = [&set_phase](const gsv::train::AudioBatchProgress &event) {
            if (!event.file.empty())
                set_phase("降噪中：" + wide_to_utf8(event.file.filename().wstring()));
        };
        // R10：同人声分离——自动设备由服务按 FRCRN 能力（CPU/CUDA）解析并只在自动模式回退。
        inference::EnhancementExecution execution;
        gsv::train::AudioBatchResult result;
        try {
            result = inference::denoise(options, token, progress, &execution);
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("降噪参数错误：" + std::string(error.what()));
        } catch (const std::exception &error) {
            if (token.stop_requested())
                throw std::runtime_error("已取消降噪");
            throw std::runtime_error(std::format("降噪失败（设备 {}）：{}",
                execution.device.empty() ? options.device : execution.device, error.what()));
        }
        if (execution.fallback)
            set_phase("降噪：已回退 " + execution.device + "（" + execution.fallback_reason + "）");
        if (token.stop_requested()) {
            throw std::runtime_error("已取消降噪");
        }
        if (result.outputs == 0 || result.failed > 0) {
            throw std::runtime_error(std::format("降噪失败（设备 {}：输出 {} 个文件，失败 {} 个）",
                execution.device.empty() ? options.device : execution.device, result.outputs, result.failed));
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
    return final_path;
}

// 仅在词时间戳之间寻找低能量位置，最长各向外看 150 ms。找不到可靠停顿时保留原端点。
std::vector<SliceCut> segment_transcript(const SliceSamples& pcm, const whisper::AsrResult& result,
                                         std::span<const float> probabilities) {
    constexpr int rate = SliceProject::kEditRate;
    const double duration = SliceProject::seconds(pcm.mono.size());
    if (pcm.mono.empty()) return {};
    const auto quiet = [&](double t) {
        const auto frame = static_cast<std::size_t>(t / .032);
        if (frame < probabilities.size() && probabilities[frame] >= .35f) return false;
        const auto center = SliceProject::sample(t);
        const auto begin = std::max<std::int64_t>(0, center - rate / 100);
        const auto end = std::min<std::int64_t>(pcm.mono.size(), center + rate / 100);
        const double threshold = std::max(.002, pcm.speech_rms * .35);
        double energy = 0;
        for (auto i = begin; i < end; ++i) energy += pcm.mono[i] * pcm.mono[i];
        return end > begin && energy < threshold * threshold * (end - begin);
    };
    const auto edge = [&](double from, double to, double fallback) {
        const double mid = (from + to) * .5;
        for (int i = 0; i <= 30; ++i) {
            const double delta = .005 * i;
            if (mid - delta < from) break;
            if (quiet(mid - delta)) return mid - delta;
            if (quiet(mid + delta)) return mid + delta;
        }
        return fallback;
    };

    struct Word { std::string text; double start, end; };
    std::vector<Word> words;
    for (const auto& token : result.tokens) {
        if (token.text.find_first_not_of(" \t\r\n") == std::string::npos ||
            !std::isfinite(token.start) || !std::isfinite(token.end)) continue;
        const double start = std::clamp(token.start, 0.0, duration);
        const double end = std::clamp(token.end, start, duration);
        if (!words.empty() && (start < words.back().end || end == start ||
                              (static_cast<unsigned char>(token.text.front()) & 0xc0) == 0x80)) {
            words.back().text += token.text;
            words.back().end = std::max(words.back().end, end);
        } else words.push_back({token.text, start, end});
    }

    std::vector<SliceCut> cuts;
    for (std::size_t first = 0; first < words.size();) {
        std::size_t last = first, pause = first;
        double best = 0;
        bool forced = false;
        for (; last + 1 < words.size(); ++last) {
            const auto& word = words[last];
            const double gap = words[last + 1].start - word.end;
            const double elapsed = word.end - words[first].start;
            const bool punctuation = word.text.contains("。") || word.text.contains("！") ||
                word.text.contains("？") || word.text.find_first_of(".!?") != std::string::npos;
            if (elapsed > 0 && (punctuation || gap > .45)) break;
            if (elapsed >= 2 && quiet(word.end + gap * .5)) {
                const double score = gap + .01 * elapsed;
                if (score > best) { best = score; pause = last; }
            }
            if (elapsed >= 6) {
                if (best > 0) last = pause;
                else forced = true;
                break;
            }
        }
        SliceCut cut;
        for (auto i = first; i <= last; ++i) cut.text += words[i].text;
        cut.text.erase(0, cut.text.find_first_not_of(" \t\r\n"));
        cut.text.erase(cut.text.find_last_not_of(" \t\r\n") + 1);
        const double a = words[first].start, b = words[last].end;
        const double previous = first ? words[first - 1].end : 0;
        const double next = last + 1 < words.size() ? words[last + 1].start : duration;
        cut.start = edge(std::max(previous, a - .15), a, a);
        cut.end = edge(b, std::min(next, b + .15), b);
        if (!cuts.empty()) cut.start = std::max(cut.start, cuts.back().end);
        cut.language = result.language.empty() ? "zh" : result.language;
        cut.confidence = -1;
        if (forced || !quiet(cut.start) || !quiet(cut.end))
            cut.review_reason = "未找到可靠停顿，请连听边界";
        if (cut.end > cut.start) cuts.push_back(std::move(cut));
        else if (!cuts.empty()) cuts.back().text += cut.text;
        first = last + 1;
    }
    return cuts;
}

namespace {
// 对连续重复只触发重新识别。真实的重复台词依然由每个独立窗口的音频决定。
bool transcript_loop(std::string_view text) {
    for (std::size_t size = 9; size <= 128 && size * 4 <= text.size(); ++size) {
        std::size_t matches = 0;
        for (std::size_t i = size; i < text.size(); ++i) {
            matches = text[i] == text[i - size] ? matches + 1 : 0;
            if (matches >= 3 * size) return true;
        }
    }
    return false;
}

// 在 16 kHz 上按 10 ms 帧找停顿，和转写使用同一份 PCM。长静音只保留两侧余量。
using Window = std::pair<std::size_t, std::size_t>;
std::vector<Window> speech_windows(std::span<const float> audio, std::span<const float> vad) {
    constexpr std::size_t frame = 160;
    std::vector<Window> pauses;
    std::size_t begin = 0;
    for (std::size_t i = 0; i < audio.size(); i += frame) {
        const auto end = std::min(audio.size(), i + frame);
        double sum = 0;
        for (auto j = i; j < end; ++j) sum += audio[j] * audio[j];
        if (sum <= .005 * .005 * (end - i)) continue;
        if (i >= begin + frame * 14) pauses.emplace_back(begin, i);
        begin = end;
    }
    if (begin == 0) return {};
    const auto limit = std::min(audio.size(), begin + 16 * frame);
    std::vector<Window> windows;
    std::size_t start = 0;
    if (!pauses.empty() && pauses.front().first == 0 && pauses.front().second > 16 * frame)
        start = pauses.front().second - 16 * frame;
    std::size_t first = 0;
    while (start < limit) {
        while (first < pauses.size() && pauses[first].second <= start) ++first;
        auto best = pauses.size();
        double score = -1;
        for (auto i = first; i < pauses.size(); ++i) {
            const auto [a, b] = pauses[i];
            if (a <= start) continue;
            if (b - a >= 90 * frame) { best = i; break; }
            const auto mid = (a + b) / 2;
            if (mid - start > 700 * frame) break;
            if (mid - start < 200 * frame || limit - mid < 100 * frame) continue;
            const double duration = double(mid - start) / 16000;
            const double width = double(b - a) / 16000;
            const double speech = mid / 512 < vad.size() ? vad[mid / 512] : 0.0;
            const double quality = width - .05 * std::abs(duration - 5) - .12 * speech;
            if (quality > score) { best = i; score = quality; }
        }
        if (best == pauses.size()) {
            // 没有可靠的停顿时不硬切音节，延至下次停顿。
            auto end = limit;
            if (limit - start > 800 * frame) {
                for (auto i = first; i < pauses.size(); ++i) {
                    const auto [a, b] = pauses[i];
                    if (a > start + 600 * frame) { end = (a + b) / 2; break; }
                }
            }
            windows.emplace_back(start, end);
            start = end;
        } else {
            const auto [a, b] = pauses[best];
            const auto mid = (a + b) / 2;
            const bool gap = b - a >= 90 * frame;
            windows.emplace_back(start, gap ? a + 16 * frame : mid);
            start = gap ? b - 16 * frame : mid;
            first = best + 1;
        }
    }
    return windows;
}
} // namespace

std::vector<SliceCut> transcribe(const SliceSamples &pcm, const std::string &model, bool use_gpu,
                                 std::stop_token token, const Progress &set_phase,
                                 const std::string& vad_model, const std::string& cache_dir) {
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
    vocsp::WhisperDecodeOptions options;
    options.beam_size = 1;
    options.token_timestamps = true;
    options.stop = token;
    const auto recognize = [&](const std::vector<float>& audio, bool full) {
        if (token.stop_requested()) throw std::runtime_error("已取消 ASR");
        vocsp::AsrResult result;
        const auto key = cache_dir.empty() ? std::string{} :
            vocsp::asr_cache_key(audio, model, "zh", asr->backend_name(), options);
        if (key.empty() || !vocsp::load_asr_cache(cache_dir, key, result)) {
            if (!asr->transcribe(audio, "zh", result, error, options))
                throw std::runtime_error("ASR 转写失败：" + error);
            if (!key.empty() && !token.stop_requested()) vocsp::save_asr_cache(cache_dir, key, result);
        } else if (full) set_phase("已复用整轨转写");
        if (token.stop_requested()) throw std::runtime_error("已取消 ASR");
        return result;
    };
    const auto result = recognize(buffer.mono, true);
    std::vector<float> probabilities;
    if (!vad_model.empty() && path_exists(vad_model)) {
        set_phase("检测语音和停顿");
        if (!inference::speech_probabilities(vad_model, buffer.mono, probabilities, error, use_gpu ? "auto" : "cpu")) probabilities.clear();
    }
    if (token.stop_requested()) throw std::runtime_error("已取消 ASR");
    set_phase("整理 ASR 文本");
    std::vector<SliceCut> cuts;
    if (transcript_loop(result.text)) {
        const auto windows = speech_windows(buffer.mono, probabilities);
        for (const auto& [start, end] : windows) {
            set_phase(std::format("整轨转写连续重复，按停顿独立重识别 {}/{}", cuts.size() + 1, windows.size()));
            const std::vector<float> audio(buffer.mono.begin() + start, buffer.mono.begin() + end);
            const auto part = recognize(audio, false);
            SliceCut cut;
            cut.start = double(start) / 16000;
            cut.end = std::min(double(end) / 16000, SliceProject::seconds(pcm.mono.size()));
            cut.language = part.language.empty() ? "zh" : part.language;
            cut.confidence = -1;
            if (!transcript_loop(part.text)) cut.text = part.text;
            cut.review_reason = cut.text.empty() ? "重识别仍不可靠，请补录台词" : "整轨转写重复，已按停顿重识别";
            cuts.push_back(std::move(cut));
        }
    } else {
        cuts = segment_transcript(pcm, result, probabilities);
    }
    if (cuts.empty()) {
        throw std::runtime_error("ASR 没有识别到可用文本");
    }
    return cuts;
}
} // namespace voc::slice_analysis
