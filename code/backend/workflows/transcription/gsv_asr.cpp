module;
#include <windows.h>

#include <cmath>

module voc.workflows.transcription.gsv_asr;
import std;
import voc.audio.codec;
import voc.inference.service.asr_auxiliary;
import voc.audio.analysis.speech_islands;
import voc.inference.service.funasr;
import voc.assets.asr_models;
import voc.assets.whisper_weights;

import voc.inference.whisper;
import voc.foundation.paths;
import voc.workflows.settings.config;
import voc.foundation.text;

extern "C++" {
namespace voc::vocsp {
namespace {

namespace fs = std::filesystem;
constexpr int kRate = 16000;
constexpr std::size_t kVadWindow = 512;

std::string utf8(const fs::path& path) {
    const auto bytes = path.u8string();
    return {bytes.begin(), bytes.end()};
}

std::string manifest_text(std::string_view raw) {
    std::string text;
    for (const char c : raw) {
        if (c == '|') text += "｜";
        else if (c == '\n' || c == '\r' || c == '\t') text += ' ';
        else if (c != '\0') text += c;
    }
    return trim_copy(text);
}

std::vector<float> keep_speech(inference::SpeechActivitySession& vad, std::vector<float> samples, std::stop_token stop) {
    const auto count = samples.size();
    samples.resize(((count + kVadWindow - 1) / kVadWindow) * kVadWindow, 0.0f);
    std::vector<float> probabilities;
    if (!vad.probabilities(samples, probabilities, stop)) return {};
    audio::VadOptions settings;
    settings.min_gap = 0.7;
    settings.min_speech = 0;
    settings.padding = 0;
    auto islands = voc::audio::islands_from_probs(probabilities, settings);
    const double duration = static_cast<double>(count) / kRate;
    const auto sample_index = [&](double seconds) {
        return std::min(count, static_cast<std::size_t>(std::llround(seconds * kRate)));
    };
    std::vector<float> speech;
    double previous_end = 0;
    for (std::size_t i = 0; i < islands.size() && !stop.stop_requested(); ++i) {
        const auto& island = islands[i];
        const double begin = std::max(previous_end, island.start - 0.4);
        const double end = i + 1 < islands.size()
            ? std::min(island.end + 0.4, (island.end + islands[i + 1].start) / 2)
            : std::min(duration, island.end + 0.4);
        const auto first = sample_index(begin);
        const auto last = sample_index(end);
        if (last > first) speech.insert(speech.end(), samples.begin() + first, samples.begin() + last);
        previous_end = end;
    }
    return speech;
}

bool publish_manifest(const fs::path& output, std::string_view contents, std::stop_token stop) {
    static std::atomic<unsigned> nonce{0};
    const auto parent = output.parent_path();
    fs::create_directories(parent);
    fs::path staging;
    do {
        staging = parent / (L".gsv-asr-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++nonce));
    } while (!fs::create_directory(staging));
    const auto draft = staging / L"manifest";
    const auto cleanup = [&] {
        std::error_code ignored;
        fs::remove(draft, ignored);
        fs::remove(staging, ignored);
    };
    try {
        std::ofstream writer(draft, std::ios::binary);
        writer.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        writer.close();
        if (!writer) throw std::runtime_error("无法保存 ASR 清单");
        if (stop.stop_requested()) {
            cleanup();
            return false;
        }
        if (!MoveFileExW(draft.c_str(), output.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(GetLastError(), std::system_category(), "发布 ASR 清单");
        }
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    return true;
}

} // namespace

Transcription transcribe_file(const std::string& path, const std::string& model,
                              const std::string& language, bool force_cpu) {
    const auto weights = model.empty() ? AppConfig::load().whisper_model : model;
    if (!path_exists(weights)) throw std::runtime_error("找不到 Whisper 模型：" + weights);
    auto audio = decode_audio(path, 24000);
    if (audio.empty()) throw std::runtime_error("读不出音频：" + path);
    resample_sinc(audio, kRate);
    std::string error;
    auto session = WhisperSession::open({.model_path = weights,
        .device = force_cpu ? WhisperDevice::Cpu : WhisperDevice::Auto}, error);
    if (!session) throw std::runtime_error("whisper 初始化失败：" + error);
    Transcription output{session->backend_name()};
    if (!session->transcribe(audio.mono, language, output.result, error))
        throw std::runtime_error("转写失败：" + error);
    return output;
}

GsvAsrOptions default_gsv_asr_options() {
    const auto config = AppConfig::load();
    GsvAsrOptions options;
    options.whisper_model = config.whisper_model;
    options.vad_model = config.vad_model;
    options.funasr_models = AppConfig::auto_asr_dir("funasr");
    return options;
}

std::span<const std::string_view> funasr_nano_languages() {
    static constexpr std::string_view languages[] = {"auto", "zh", "yue", "ja", "en", "ko"};
    return languages;
}

GsvAsrResult run_gsv_asr(const GsvAsrOptions& options, std::stop_token stop,
                        const std::function<void(const GsvAsrProgress&)>& progress) {
    if (stop.stop_requested()) return {.cancelled = true};
    const bool use_ct2 = !options.ct2_model.empty() || !options.ct2_preset.empty();
    const bool use_funasr = !options.funasr_variant.empty();
    const bool use_uniasr = options.funasr_variant == "nano" && options.language == "yue";
    if (use_ct2 && use_funasr) throw std::invalid_argument("请选择一个 ASR 引擎");
    if (options.input_dir.empty() || options.output_dir.empty() || (!use_ct2 && !use_funasr && options.whisper_model.empty())) {
        throw std::invalid_argument("需要输入目录、输出目录和 ASR 权重");
    }
    if (options.precision != "auto" && (!use_ct2 || (options.precision != "float32" &&
        options.precision != "float16" && options.precision != "int8"))) {
        throw std::invalid_argument("CTranslate2 精度支持 auto、float32、float16、int8");
    }
    if (options.device != "auto" && options.device != "cpu" && options.device != "cuda") {
        throw std::invalid_argument("设备需要 auto、cpu 或 cuda");
    }
    if (!whisper_language_supported(options.language)) throw std::invalid_argument("未知 Whisper 语言：" + options.language);
    if (use_funasr) {
        if (options.funasr_variant == "paraformer" && options.language != "zh") {
            throw std::invalid_argument("达摩 Paraformer 的标注语言请选择 zh");
        }
        const auto languages = funasr_nano_languages();
        if (options.funasr_variant == "nano" &&
            std::ranges::find(languages, std::string_view(options.language)) == languages.end()) {
            throw std::invalid_argument("Fun-ASR-Nano 标注语言支持 auto、zh、en、ja、ko 和 yue");
        }
    }
    auto input = fs::absolute(to_path(options.input_dir)).lexically_normal();
    if (input.filename().empty()) input = input.parent_path();
    if (!fs::is_directory(input) || input.filename().empty()) throw std::invalid_argument("请选择有目录名的输入目录");
    const auto speaker = utf8(input.filename());
    const auto output = fs::absolute(to_path(options.output_dir)) / (input.filename().wstring() + L".list");

    std::vector<fs::path> files;
    for (const auto& item : fs::directory_iterator(input)) {
        if (stop.stop_requested()) return {.cancelled = true};
        if (item.is_regular_file() && item.path() != output) files.push_back(item.path());
    }
    std::ranges::sort(files, {}, [](const fs::path& path) { return utf8(path.filename()); });
    if (files.empty()) throw std::invalid_argument("输入目录没有文件");
    GsvAsrProgress update{.total = files.size()};
    if (progress) progress(update);

    std::unique_ptr<inference::SpeechActivitySession> vad;
    if (!use_funasr && !options.vad_model.empty()) vad = std::make_unique<inference::SpeechActivitySession>(options.vad_model, options.device == "cpu" ? "cpu" : "auto");
    if (stop.stop_requested()) return {.cancelled = true};
    std::string error;
    std::unique_ptr<WhisperSession> model;
    std::unique_ptr<inference::PunctuationSession> punctuation;
    std::unique_ptr<inference::CantoneseSession> uniasr;
    std::optional<FunAsrSession> funasr;
    const auto report_funasr_device = [&] {
        const auto name = options.funasr_variant == "nano" ? "Fun-ASR-Nano" : "Paraformer";
        update.backend = std::format("{} · {}", name, funasr->using_cuda() ? "CUDA" : "CPU");
        if (!funasr->fallback_reason().empty()) update.note = "已回退 CPU，" + funasr->fallback_reason();
    };
    const auto uniasr_path = to_path(options.funasr_models) / L"uniasr-yue";
    if (use_funasr) {
        if (!use_uniasr) funasr.emplace(options.device);
        if (use_uniasr) {
            update.note = "正在准备粤语 UniASR 权重";
            if (progress) progress(update);
            if (!prepare_uniasr_assets(uniasr_path, stop)) return {.cancelled = true};
            uniasr = std::make_unique<inference::CantoneseSession>(uniasr_path, options.device);
            update.note.clear();
            update.backend = uniasr->using_cuda() ? "UniASR 粤语 · CUDA" : "UniASR 粤语 · CPU";
        } else if (!funasr_assets_available(options.funasr_models, options.funasr_variant)) {
            update.note = "正在准备原生 FunASR 权重";
            if (progress) progress(update);
            if (!prepare_funasr_assets(options.funasr_models, options.funasr_variant, stop)) return {.cancelled = true};
            update.note.clear();
        }
        if (!use_uniasr) report_funasr_device();
    } else {
        WhisperRequest request{.model_path = options.whisper_model, .require_extended = true};
        if (options.device == "cpu") request.device = WhisperDevice::Cpu;
        if (options.device == "cuda") request.device = WhisperDevice::Cuda;
        if (use_ct2) {
            request.engine = WhisperEngine::CTranslate2;
            request.precision = options.precision;
            request.model_path = options.ct2_model.empty() ? ct2_preset_path(options.ct2_preset) : options.ct2_model;
            if (!options.ct2_preset.empty()) {
                if (!path_exists(path_join(request.model_path, "model.bin"))) {
                    update.note = "正在准备 Faster-Whisper 权重";
                    if (progress) progress(update);
                }
                if (!prepare_ct2_preset(options.ct2_preset, request.model_path, stop)) return {.cancelled = true};
                update.note.clear();
            }
        }
        model = WhisperSession::open(request, error);
        if (!model) throw std::runtime_error(error);
        update.backend = use_ct2 ? model->backend_name() : (model->using_gpu() ? "CUDA" : "CPU");
    }
    if (stop.stop_requested()) return {.cancelled = true};
    if (progress) progress(update);

    GsvAsrResult result;
    std::string manifest;
    const WhisperDecodeOptions decode{.beam_size = 5, .token_timestamps = false, .stop = stop};
    const bool funasr_routing = use_ct2 && model->is_multilingual() && !options.funasr_models.empty();
    auto routed_decode = decode;
    routed_decode.defer_chinese_decode = funasr_routing;
    bool nano_ready = false;
    std::string nano_failure, uniasr_failure;
    const auto route = [&](std::string_view language, const std::vector<float>& audio) -> std::string {
        if (!funasr_routing || (language != "zh" && language != "yue") || stop.stop_requested()) return {};
        const bool is_yue = language == "yue";
        auto& unavailable = is_yue ? uniasr_failure : nano_failure;
        const char* name = is_yue ? "UniASR" : "Fun-ASR-Nano";
        if (unavailable.empty() && (is_yue ? !uniasr : !nano_ready)) {
            try {
                if (is_yue) {
                    if (!prepare_uniasr_assets(uniasr_path, stop)) return {};
                    uniasr = std::make_unique<inference::CantoneseSession>(uniasr_path, options.device);
                } else {
                    funasr.emplace(options.device);
                    if (!prepare_funasr_assets(options.funasr_models, "nano", stop)) return {};
                    nano_ready = true;
                }
            } catch (const std::exception& failure) {
                unavailable = failure.what();
            }
        }
        try {
            if (!unavailable.empty()) throw std::runtime_error(unavailable);
            auto text = is_yue ? uniasr->transcribe(audio, stop)
                : funasr->transcribe(options.funasr_models, "nano", audio, stop);
            if (stop.stop_requested()) return {};
            if (text.empty() || !is_valid_utf8(text)) throw std::runtime_error("模型未返回有效文本");
            update.note = std::string(is_yue ? "粤语转写使用 " : "普通话转写使用 ") + name +
                          ((is_yue ? uniasr->using_cuda() : funasr->using_cuda()) ? " · CUDA" : " · CPU");
            return text;
        } catch (const std::exception& failure) {
            update.note = std::string(name) + " 转写失败，使用 CTranslate2 结果：" + failure.what();
            return {};
        }
    };
    for (const auto& file : files) {
        if (stop.stop_requested()) break;
        update.file = utf8(file.filename());
        update.error.clear();
        update.note.clear();
        try {
            const auto path = utf8(file);
            auto audio = decode_audio(path, kRate);
            if (stop.stop_requested()) break;
            if (audio.empty() || !std::ranges::all_of(audio.mono, [](float sample) { return std::isfinite(sample); })) {
                throw std::runtime_error("音频为空或含无效采样");
            }
            auto speech = vad ? keep_speech(*vad, funasr_routing ? audio.mono : std::move(audio.mono), stop)
                              : std::vector<float>{};
            const auto& whisper_audio = vad ? speech : audio.mono;
            if (stop.stop_requested()) break;
            if (whisper_audio.empty()) throw std::runtime_error("未检测到语音");
            AsrResult transcript;
            if (use_funasr) {
                transcript.language = options.language;
                transcript.text = use_uniasr ? uniasr->transcribe(audio.mono, stop)
                    : funasr->transcribe(options.funasr_models, options.funasr_variant, audio.mono, stop);
                if (!use_uniasr) report_funasr_device();
                else update.backend = uniasr->using_cuda() ? "UniASR 粤语 · CUDA" : "UniASR 粤语 · CPU";
                if (options.funasr_variant == "paraformer" && !transcript.text.empty() && !stop.stop_requested()) {
                    if (!punctuation) {
                        const auto directory = to_path(options.funasr_models) / L"punc";
                        update.note = "正在准备达摩标点模型";
                        if (progress) progress({.finished = update.finished, .total = update.total, .note = update.note});
                        if (!prepare_punctuation_assets(directory, stop)) break;
                        punctuation = std::make_unique<inference::PunctuationSession>(
                            directory / L"model.onnx", options.device == "cpu" ? "cpu" : "auto");
                        update.note.clear();
                    }
                    if (stop.stop_requested()) break;
                    transcript.text = punctuation->restore(transcript.text);
                    update.backend += punctuation->using_directml() ? " · 标点 DirectML" : " · 标点 CPU";
                }
            } else if (use_ct2) {
                transcript.text = route(options.language, audio.mono);
                if (!transcript.text.empty()) {
                    transcript.language = options.language;
                } else if (!stop.stop_requested()) {
                    if (!model->transcribe(whisper_audio, options.language, transcript, error, routed_decode)) {
                        if (stop.stop_requested()) break;
                        throw std::runtime_error(error);
                    }
                    if (options.language == "auto" && funasr_routing &&
                        (transcript.language == "zh" || transcript.language == "yue")) {
                        auto localized = route(transcript.language, audio.mono);
                        if (!localized.empty()) {
                            transcript.text = std::move(localized);
                        } else if (transcript.text.empty() && !stop.stop_requested()) {
                            const auto detected_language = transcript.language;
                            if (!model->transcribe(whisper_audio, detected_language, transcript, error, decode)) {
                                if (stop.stop_requested()) break;
                                throw std::runtime_error(error);
                            }
                        }
                    }
                }
            } else if (!model->transcribe(whisper_audio, options.language, transcript, error, decode)) {
                if (stop.stop_requested()) break;
                throw std::runtime_error(error);
            }
            if (stop.stop_requested()) break;
            auto text = manifest_text(transcript.text);
            if (transcript.language.empty() || text.empty() || !is_valid_utf8(text)) {
                throw std::runtime_error("识别结果没有有效文本或语言");
            }
            for (char& c : transcript.language) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
            if (!manifest.empty()) manifest += '\n';
            manifest += path + '|' + speaker + '|' + transcript.language + '|' + text;
            ++result.succeeded;
        } catch (const std::exception& failure) {
            if (stop.stop_requested()) break;
            ++result.failed;
            update.error = failure.what();
        }
        update.finished = result.succeeded + result.failed;
        if (progress) progress(update);
    }
    result.cancelled = stop.stop_requested();
    if (!result.cancelled && result.succeeded) {
        if (publish_manifest(output, manifest, stop)) result.manifest = utf8(output);
        else result.cancelled = true;
    }
    return result;
}

} // namespace voc::vocsp
} // extern "C++"
