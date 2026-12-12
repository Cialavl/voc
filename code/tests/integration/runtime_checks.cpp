#include "../../backend/inference/service/runtime/gpu_abi/onnxruntime.h"
#include <windows.h>
#include <cmath>
import voc.inference.service.runtime;
import std;
import voc.audio.buffer.audio_clip;
import voc.audio.wav;
import voc.audio.codec;
import voc.audio.ffmpeg;
import gsv;
import gsv.cache;
import voc.inference.service.rvc.cache;
import voc.models.audio_batch;
import voc.inference.service.whisper.asr_cache;
import voc.models.whisper.common.types;
import voc.tasks.tasks;
import voc.audio.resampling;

import voc.foundation.text;

using namespace std::chrono_literals;
template<class Test>
void require(Test condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Value>
auto completion(voc::tasks::Latest<Value>& task) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        if (auto result = task.poll()) return *result;
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("task timed out");
}

void check_audio_resampling() {
    const std::vector<float> input(4800 * 2, 1.5f);
    std::vector<float> mono(3200), low_rate(1600);
    const auto mono_frames = voc::audio::resample_to_mono_soxr(input, 2, 48000, 32000, mono);
    require(mono_frames == mono.size(), "incorrect 32 kHz frame count");
    const auto frames = voc::audio::resample_mono_soxr(mono, 32000, 16000, low_rate);
    require(frames == low_rate.size(), "incorrect 16 kHz frame count");
    require(std::abs(low_rate[800] - 1.5f) < 0.01f, "resampler clipped float headroom");
    auto short_buffer = std::span(low_rate).first(low_rate.size() - 1);
    require(!voc::audio::resample_mono_soxr(mono, 32000, 16000, short_buffer),
            "resampler accepted truncated output");
}

void check_media_codecs() {
    namespace fs = std::filesystem;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / ("voc-media-" + std::to_string(tick));
    require(fs::create_directory(root), "media fixture already exists");
    struct Fixture {
        fs::path root;
        ~Fixture() {
            std::error_code ignored;
            for (const auto* name : {L"双声道.m4a", L"副本.mp3", L"损坏.mp4", L"unsupported.m4a"})
                fs::remove(root / name, ignored);
            fs::remove(root, ignored);
        }
    } fixture{root};
    const auto file = root / L"双声道.m4a";
    constexpr int rate = 48000;
    std::vector<float> stereo(rate * 2);
    for (int i = 0; i < rate; ++i) {
        stereo[2 * i] = 0.35f * std::sin(2 * std::numbers::pi * 550 * i / rate);
        stereo[2 * i + 1] = 0.35f * std::sin(2 * std::numbers::pi * 400 * i / rate);
    }
    voc::audio::encode_m4a(file, stereo, 2, rate, 192);
    const auto decoded = voc::audio::decode_media(file, 0, true);
    require(decoded.sample_rate == rate && decoded.channels == 2 && decoded.source_channels == 2,
            "lost native M4A layout");
    require(decoded.samples.size() >= stereo.size() && decoded.samples.size() < stereo.size() + 2 * 1024,
            "unexpected AAC delay or truncated audio");
    double error = 0;
    for (int i = 0; i < 960; ++i)
        error += std::abs(decoded.samples[i] - stereo[i]);
    require(error / 960 < 0.05, "AAC priming shifted the start of the recording");

    const auto copy = root / L"副本.mp3";
    fs::copy_file(file, copy);
    const auto mono = voc::vocsp::decode_audio(voc::wide_to_utf8(copy.wstring()), 24000);
    require(mono.sample_rate == 24000 && mono.mono.size() == (decoded.samples.size() / 2 + 1) / 2,
            "workshop resampling lost the tail");
    require(mono.mono == voc::audio::decode_media(file, 24000).samples,
            "container detection changed with the extension");

    const auto broken = root / L"损坏.mp4";
    std::ofstream(broken, std::ios::binary) << "not a media file";
    const auto path = voc::wide_to_utf8(broken.wstring());
    bool rejected = false;
    try {
        (void)voc::vocsp::decode_audio(path);
    } catch (const std::runtime_error& e) {
        const std::string_view message(e.what());
        rejected = message.contains("FFmpeg") && message.contains(path);
    }
    require(rejected, "broken audio did not preserve the FFmpeg error and source path");
    const auto unsupported = root / "unsupported.m4a";
    rejected = false;
    try {
        voc::audio::encode_m4a(unsupported, stereo, 2, rate, 192, "unavailable_encoder");
    } catch (const std::runtime_error& e) {
        rejected = std::string_view(e.what()).contains("unavailable_encoder");
    }
    require(rejected && !fs::exists(unsupported), "unavailable encoder was silently replaced");
}

void check_whisper_cache_keys() {
    namespace fs = std::filesystem;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    struct Fixture {
        fs::path root;
        ~Fixture() {
            std::error_code ignored;
            for (const auto& name : {"one", "two"}) {
                fs::remove(root / name / "model.bin", ignored);
                fs::remove(root / name, ignored);
            }
            fs::remove(root, ignored);
        }
    } fixture{fs::temp_directory_path() / ("voc-whisper-cache-" + std::to_string(tick))};
    const auto first = fixture.root / "one" / "model.bin";
    const auto second = fixture.root / "two" / "model.bin";
    for (const auto& path : {first, second}) {
        fs::create_directories(path.parent_path());
        std::ofstream(path) << "model";
    }
    const std::vector<float> audio = {0.0F, 0.5F, -0.5F};
    voc::whisper::WhisperDecodeOptions decode;
    const auto key = [&](const fs::path& model, std::string_view backend = "CPU") {
        return voc::vocsp::asr_cache_key(audio, voc::wide_to_utf8(model.wstring()), "zh", backend, decode);
    };
    const auto before = key(first);
    require(!before.empty(), "valid Whisper model did not produce a cache key");
    require(before == key(first.parent_path() / "." / first.filename()), "canonical model alias missed the cache");
    const auto directory = voc::wide_to_utf8(fixture.root.wstring());
    const auto cache = fixture.root / (before + ".asr");
    voc::whisper::AsrResult result, restored;
    result.language = "zh";
    result.seconds = 1.2345678;
    result.text = "中文\tEnglish\n";
    result.tokens.push_back({result.text, 0.00012345, result.seconds});
    require(voc::vocsp::save_asr_cache(directory, before, result) &&
            voc::vocsp::load_asr_cache(directory, before, restored) && restored.tokens.size() == 1 &&
            restored.tokens.front().start == result.tokens.front().start &&
            restored.tokens.front().end == result.seconds && restored.tokens.front().text == result.text &&
            restored.text == result.text && restored.language == result.language, "lossy Whisper cache round trip");
    fs::resize_file(cache, fs::file_size(cache) - 1);
    require(!voc::vocsp::load_asr_cache(directory, before, restored), "truncated Whisper cache accepted");
    fs::remove(cache);
    require(before != key(second), "Whisper cache mixed models with equal filenames");
    require(before != key(first, "CUDA"), "Whisper cache mixed CPU and CUDA");
    decode.beam_size = 4;
    require(before != key(first), "Whisper cache mixed decode options");
    decode.beam_size = 1;
    fs::last_write_time(first, fs::last_write_time(first) + 2s);
    require(before != key(first), "Whisper cache reused a replaced model");
    require(key(fixture.root / "missing.bin").empty(), "missing model produced a cache key");
}

void check_session_keys() {
    namespace fs = std::filesystem;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    struct Fixture {
        fs::path root;
        ~Fixture() {
            std::error_code ec;
            for (const auto* file : {"bundle/t2s.pt", "bundle", "gpt.ckpt", "net.pth", "base.pth", "a.index", "ref.wav"})
                fs::remove(root / file, ec);
            fs::remove(root, ec);
        }
    } fixture{fs::temp_directory_path() / ("voc-session-" + std::to_string(tick))};
    fs::create_directories(fixture.root / "bundle");
    const auto path = [&](const char* item) { return voc::wide_to_utf8((fixture.root / item).wstring()); };
    for (const auto* file : {"bundle/t2s.pt", "gpt.ckpt", "net.pth", "base.pth", "a.index", "ref.wav"})
        std::ofstream(fixture.root / file) << "first";
    const auto replace = [&](const char* item) {
        const auto file = fixture.root / item;
        const auto previous = fs::last_write_time(file);
        std::ofstream(file) << "other"; // same path and size
        fs::last_write_time(file, previous + 2s);
    };
    gsv::Request request;
    request.models_dir = path("bundle");
    request.ref_wav = path("ref.wav");
    const gsv::WeightSources weights{path("gpt.ckpt"), path("net.pth"), path("base.pth")};
    const auto model = [&] { return gsv::model_key(request, weights); };
    const auto ref = [&] { return gsv::reference_key(request); };
    const auto rvc = [&] {
        return voc::inference::conversion_key(path(""), path("net.pth"), path("a.index"), "cpu", 0, "fp32");
    };
    auto conversion = rvc();
    require(conversion == rvc(), "unchanged RVC cache miss");
    replace("a.index");
    require(conversion != rvc(), "replaced index reused");
    conversion = rvc();
    auto previous = model();
    for (const auto* file : {"bundle/t2s.pt", "gpt.ckpt", "net.pth", "base.pth"}) {
        require(previous == model(), "unchanged GSV model cache miss");
        replace(file);
        require(previous != model(), "replaced GSV weight reused");
        previous = model();
    }
    require(conversion != rvc(), "replaced RVC model reused");
    const auto reference = ref();
    require(reference == ref(), "unchanged reference cache miss");
    replace("ref.wav");
    require(reference != ref() && previous == model(), "reference change must only invalidate reference");
    const auto current = ref();
    request.ref_text = "new prompt";
    require(current != ref(), "reference text ignored");
    fs::remove(fixture.root / "gpt.ckpt");
    require(previous != model(), "removed weight reused");
}

void check_gsv_input_validation() {
    namespace fs = std::filesystem;
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    struct Fixture {
        fs::path root;
        ~Fixture() {
            std::error_code ignored;
            for (const auto* path : {"ref.wav", "a/model.ckpt", "a", "b/onnx-model", "b"})
                fs::remove(root / path, ignored);
            fs::remove(root, ignored);
        }
    } fixture{fs::temp_directory_path() / ("voc-gsv-inputs-" + std::to_string(tick))};
    const auto reference = fixture.root / "ref.wav";
    fs::create_directories(fixture.root / "a");
    fs::create_directories(fixture.root / "b/onnx-model");
    std::ofstream(fixture.root / "a/model.ckpt") << "fixture";
    const auto ref_path = voc::wide_to_utf8(reference.wstring());
    for (const auto frames : {47999, 48000, 160000, 160001}) {
        const std::vector<std::int16_t> samples(frames, 100);
        voc::audio::write_wav_pcm16(reference, samples, 16000);
        const auto validated = gsv::validate_reference_audio(ref_path);
        require(validated.ok == (frames >= 48000 && frames <= 160000), "GSV reference time boundary");
    }
    std::ofstream(reference, std::ios::binary) << "invalid WAV";
    require(!gsv::validate_reference_audio(ref_path).ok, "GSV accepted broken reference audio");

    std::promise<void> started, resume;
    const auto gate = resume.get_future().share();
    voc::tasks::Latest<std::vector<gsv::train::UvrPreset>> scan;
    scan.submit([dir = fixture.root / "a", &started, gate](std::stop_token stop) {
        started.set_value();
        gate.wait_for(5s);
        return gsv::train::list_uvr_presets(dir, stop);
    });
    require(started.get_future().wait_for(5s) == std::future_status::ready, "UVR scan did not start");
    scan.submit([dir = fixture.root / "b"](std::stop_token stop) {
        return gsv::train::list_uvr_presets(dir, stop);
    });
    resume.set_value();
    const auto [presets, error] = completion(scan);
    require(!error && presets && presets->size() == 1 && presets->front().directory &&
            presets->front().name == "onnx-model", "UVR returned a stale preset or lost directory metadata");
    fs::remove(fixture.root / "b/onnx-model");
    require(gsv::train::list_uvr_presets(fixture.root / "b").empty(), "removed UVR preset still present");
}

int check_gpu_abi(const std::filesystem::path& dll) {
    using Library = std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)>;
    const Library library(LoadLibraryW(dll.c_str()), &FreeLibrary);
    if (!library) {
        std::cerr << "Cannot load GPU module, Win32 error " << GetLastError() << '\n';
        return 1;
    }
    const auto open = reinterpret_cast<VocInferenceGpuOpen>(GetProcAddress(library.get(), "voc_inference_gpu_open"));
    if (!open) return 1;
    std::vector<unsigned> supported;
    if (dll.filename() == "voc_ggml_gpu.dll") {
        if (!GetProcAddress(library.get(), "voc_funasr_transcribe")) return 1;
        supported = {VOC_INFERENCE_WHISPER, VOC_INFERENCE_FUNASR};
    }
    if (dll.filename() == "voc_ct2_gpu.dll") supported = {VOC_INFERENCE_CT2};
    if (dll.filename() == "voc_torch_gpu.dll") {
        if (!GetProcAddress(library.get(), "voc_torch_asr_v1")) return 1;
        supported = {VOC_INFERENCE_GSV, VOC_INFERENCE_RVC, VOC_INFERENCE_RVC_REALTIME,
                     VOC_INFERENCE_RVC_TRAINING, VOC_INFERENCE_TORCH_ASR};
    }
    if (dll.filename() == "voc_onnxruntime_gpu.dll") {
        const auto query = reinterpret_cast<VocOrtQuery>(GetProcAddress(library.get(), "voc_ort_service_query"));
        if (!query || query(VOC_ORT_SERVICE_ABI + 1) || GetProcAddress(library.get(), "OrtGetApiBase")) return 1;
        const auto* api = query(VOC_ORT_SERVICE_ABI);
        if (!api || api->abi != VOC_ORT_SERVICE_ABI || api->size < sizeof(VocOrtService) ||
            !api->create || !api->release || !api->open || !api->close || !api->run || !api->release_outputs)
            return 1;
        supported = {VOC_INFERENCE_ONNXRUNTIME};
    }
    if (supported.empty()) return 1;
    // Every capability must be reachable through the shared host loader,
    // including both RVC inference and training on the same Torch image.
    for (auto id : supported) {
        const auto backend = static_cast<VocInferenceBackend>(id);
        auto service = voc::gpu::RuntimeLibrary::open_engine(backend, dll.parent_path());
        if (!service || !std::filesystem::equivalent(service.path(), dll)) return 1;
        if (backend == VOC_INFERENCE_GSV && (!service.symbol<void*>("gsv_gpu_run") ||
            !service.symbol<void*>("gsv_train_run") || !service.symbol<void*>("gsv_prepare_dataset_gpu"))) return 1;
        if (backend == VOC_INFERENCE_RVC && !service.symbol<void*>("voc_rvc_gpu_convert")) return 1;
        if (backend == VOC_INFERENCE_RVC_TRAINING && !service.symbol<void*>("voc_rvc_train_gpu_run")) return 1;
    }
    for (auto version : {VOC_INFERENCE_GPU_ABI, VOC_INFERENCE_GPU_ABI + 1u}) {
        for (unsigned id = 1; id <= VOC_INFERENCE_TORCH_ASR + 1; ++id) {
            const Library reference(static_cast<HMODULE>(open(version, id)), &FreeLibrary);
            const bool expected = version == VOC_INFERENCE_GPU_ABI && std::ranges::contains(supported, id);
            if (bool(reference) != expected || (reference && reference.get() != library.get())) {
                std::cerr << "Unexpected module for ABI " << version << ", capability " << id << '\n';
                return 1;
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--abi")
        return check_gpu_abi(std::filesystem::current_path() / argv[2]);
    voc::tasks::Latest<int> slow, independent;
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    slow.submit([&entered, gate](std::stop_token) {
        entered.set_value();
        gate.wait_for(5s);
        return 1;
    });
    require(entered.get_future().wait_for(5s) == std::future_status::ready, "worker did not start");
    independent.submit([](std::stop_token) { return 42; });
    require(completion(independent).first == 42, "independent page blocked");
    slow.submit([](std::stop_token) { return 2; });
    slow.submit([](std::stop_token) { return 3; });
    release.set_value();
    require(completion(slow).first == 3, "stale result published");
    slow.submit([](std::stop_token) -> int { throw std::runtime_error("test failure"); });
    require(bool(completion(slow).second), "worker exception lost");

    voc::tasks::Lane cancellable;
    std::promise<bool> cancelled;
    auto result = cancelled.get_future();
    cancellable.submit([&cancelled](std::stop_token stop) {
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!stop.stop_requested() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(1ms);
        cancelled.set_value(stop.stop_requested());
    });
    cancellable.cancel();
    require(result.wait_for(6s) == std::future_status::ready && result.get(), "cancellation lost");
    const auto peaks = voc::compute_peaks({0, 0, 0, 0, 1}, 2);
    require(peaks.values.size() == 2 && peaks.values.back() == 1.f, "waveform lost its last sample");
    require(std::abs(peaks.threshold - std::sqrt(.2f)) < .0001f, "incorrect RMS");
    require(voc::compute_peaks({}, 5).values.empty(), "empty audio");
    if (voc::audio::soxr_resampling_available()) {
        check_audio_resampling();
        std::cout << "Static soxr downmix and resampling checks passed.\n";
    }
    check_media_codecs();
    std::cout << "Static FFmpeg decode, resampling, AAC timing and error checks passed.\n";
    check_whisper_cache_keys();
    std::cout << "Whisper model, backend and decode cache identity checks passed.\n";
    check_session_keys();
    std::cout << "GSV / RVC replacement and reuse checks passed.\n";
    check_gsv_input_validation();
    std::cout << "GSV reference boundaries and UVR preset refresh checks passed.\n";
    std::cout << "Independent pages, latest result, failure, cancellation and waveform checks passed.\n";
}
