#include "../../backend/inference/service/runtime/gpu_abi/onnxruntime.h"
#include <windows.h>
#include <cmath>
#include <cstddef>
import voc.inference.service.runtime;
import std;
import voc.inference.service.rvc;
import voc.inference.service.rvc.gpu_abi;
import voc.inference.service.rvc.rules;
import voc.audio.buffer.audio_clip;
import voc.audio.wav;
import voc.audio.codec;
import voc.audio.ffmpeg;
import gsv;
import gsv.cache;
import voc.inference.service.rvc.cache;
import voc.audio.batch;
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

// R01/R04：RVC GPU 插件 v2 契约的纯规则回归（不加载真实 DLL/权重；真实 DLL 导出由 --abi 检查）。
void check_rvc_gpu_abi_contract() {
    using namespace voc;
    static_assert(VOC_RVC_GPU_API_VERSION == 2u, "RVC GPU plugin ABI must be version 2");
    static_assert(offsetof(VocRvcGpuOptionsV2, struct_size) == 0,
                  "VocRvcGpuOptionsV2.struct_size must be the first field");
    static_assert(offsetof(VocRvcGpuOptionsV2, api_version) == sizeof(std::uint32_t),
                  "VocRvcGpuOptionsV2.api_version must be the second field");
    static_assert(offsetof(VocRvcRealtimeConfigC, struct_size) == 0,
                  "VocRvcRealtimeConfigC.struct_size must be the first field");
    static_assert(offsetof(VocRvcRealtimeConfigC, api_version) == sizeof(std::uint32_t),
                  "VocRvcRealtimeConfigC.api_version must be the second field");

    // —— R01：版本化头部校验（错误版本 / 过小 struct_size / 尾部扩展兼容） ——
    const std::size_t option_size = sizeof(VocRvcGpuOptionsV2);
    require(validate_rvc_gpu_abi_header(VOC_RVC_GPU_API_VERSION, option_size, option_size,
                                        VOC_RVC_GPU_API_VERSION, "RVC GPU 转换插件").has_value(),
            "matching RVC GPU ABI header was rejected");
    require(validate_rvc_gpu_abi_header(VOC_RVC_GPU_API_VERSION, option_size + 16, option_size,
                                        VOC_RVC_GPU_API_VERSION, "RVC GPU 转换插件").has_value(),
            "same-version tail-extended struct_size must be accepted");
    const auto wrong_version = validate_rvc_gpu_abi_header(1u, option_size, option_size,
                                                           VOC_RVC_GPU_API_VERSION, "RVC GPU 转换插件");
    require(!wrong_version.has_value() && wrong_version.error().contains("接口版本不兼容") &&
                wrong_version.error().contains("必须与主程序同版本重建"),
            "api_version mismatch must be rejected with incompatibility/rebuild text");
    const auto refused_version = validate_rvc_gpu_abi_header(0u, option_size, option_size,
                                                             VOC_RVC_GPU_API_VERSION, "RVC GPU 转换插件");
    require(!refused_version.has_value(), "version 0 negotiation refusal must be rejected");
    const auto small_size = validate_rvc_gpu_abi_header(VOC_RVC_GPU_API_VERSION, option_size - 8, option_size,
                                                        VOC_RVC_GPU_API_VERSION, "RVC GPU 转换插件");
    require(!small_size.has_value() && small_size.error().contains("布局不兼容") &&
                small_size.error().contains("必须与主程序同版本重建"),
            "too-small struct_size must be rejected with layout/rebuild text");

    // —— R04：v2 转换请求入口校验（空指针 / 旧版本 / 过小结构 / 不完整批量请求） ——
    const auto null_request = validate_rvc_gpu_convert_request<VocRvcGpuOptionsV2>(nullptr, VOC_RVC_GPU_API_VERSION);
    require(!null_request.has_value() && null_request.error() == "RVC GPU 模块收到空参数",
            "null options pointer must be rejected");
    VocRvcGpuOptionsV2 probe{};
    probe.struct_size = sizeof(probe);
    probe.api_version = 1u;
    probe.input_wav = "in.wav";
    const auto old_request = validate_rvc_gpu_convert_request(&probe, VOC_RVC_GPU_API_VERSION);
    require(!old_request.has_value() && old_request.error().contains("接口版本不兼容") &&
                old_request.error().contains("必须与主程序同版本重建"),
            "request with old api_version must be rejected before conversion");
    probe.api_version = VOC_RVC_GPU_API_VERSION;
    probe.struct_size = sizeof(probe) - sizeof(std::uint32_t);
    const auto short_request = validate_rvc_gpu_convert_request(&probe, VOC_RVC_GPU_API_VERSION);
    require(!short_request.has_value() && short_request.error().contains("布局不兼容"),
            "request with too-small struct_size must be rejected");
    probe.struct_size = sizeof(probe);
    probe.input_wav = nullptr;
    const auto no_input = validate_rvc_gpu_convert_request(&probe, VOC_RVC_GPU_API_VERSION);
    require(!no_input.has_value() && no_input.error().contains("缺少输入路径"),
            "request without any input path must be rejected");
    probe.input_wav = "dir";
    probe.input_file_count = 2;
    probe.input_files = nullptr;
    const auto broken_batch = validate_rvc_gpu_convert_request(&probe, VOC_RVC_GPU_API_VERSION);
    require(!broken_batch.has_value() && broken_batch.error().contains("input_files"),
            "input_file_count>0 with null input_files must be rejected");
    // 多选批量时单文件字段可为空串（界面会清空 input_wav），不能被误拒。
    const char* batch_files[] = {"C:/in/a.wav"};
    probe.input_wav = "";
    probe.input_files = batch_files;
    probe.input_file_count = 1;
    require(validate_rvc_gpu_convert_request(&probe, VOC_RVC_GPU_API_VERSION).has_value(),
            "multi-select batch request with cleared input_wav must pass validation");

    // —— R04：请求字段 ↔ RvcOptions 双向往返相等（含批量/复现/设备/精度字段） ——
    RvcOptions original;
    original.input_wav = "D:/in/a.wav";
    original.output_wav = "D:/out/a.wav";
    original.rvc_root = "D:/rvc";
    original.model_path = "D:/rvc/model.pth";
    original.index_path = "D:/rvc/added.index";
    original.pitch = 7;
    original.index_rate = 0.42F;
    original.protect = 0.21F;
    original.rms_mix = 0.63F;
    original.resample_sr = 48000;
    original.sid = 3;
    original.f0_method = "fcpe";
    original.output_format = 4;
    original.bitrate_kbps = 320;
    original.use_cuda = true;
    original.automatic_device = false;
    original.use_directml = false;
    original.device_index = 2;
    original.use_fp16 = true;
    original.fp16_mode = "on";
    original.x_pad = 3;
    original.x_query = 10;
    original.x_center = 60;
    original.x_max = 65;
    original.seed = 1234567890123LL;
    original.batch = true;
    original.recursive = true;
    original.overwrite = false;
    original.output_dir = "D:/out/batch";
    original.input_files = {"C:/音频/一.wav", "C:/音频/二.flac"};
    std::vector<const char*> input_ptrs;
    for (const auto& file : original.input_files) input_ptrs.push_back(file.c_str());

    const auto require_same = [](const RvcOptions& a, const RvcOptions& b) {
        require(a.input_wav == b.input_wav && a.output_wav == b.output_wav && a.rvc_root == b.rvc_root &&
                    a.model_path == b.model_path && a.index_path == b.index_path && a.pitch == b.pitch &&
                    a.index_rate == b.index_rate && a.protect == b.protect && a.rms_mix == b.rms_mix &&
                    a.resample_sr == b.resample_sr && a.sid == b.sid && a.f0_method == b.f0_method &&
                    a.output_format == b.output_format && a.bitrate_kbps == b.bitrate_kbps &&
                    a.use_cuda == b.use_cuda && a.automatic_device == b.automatic_device &&
                    a.use_directml == b.use_directml && a.device_index == b.device_index &&
                    a.use_fp16 == b.use_fp16 && a.fp16_mode == b.fp16_mode && a.x_pad == b.x_pad &&
                    a.x_query == b.x_query && a.x_center == b.x_center && a.x_max == b.x_max &&
                    a.seed == b.seed && a.batch == b.batch && a.recursive == b.recursive &&
                    a.overwrite == b.overwrite && a.output_dir == b.output_dir &&
                    a.input_files == b.input_files,
                "RvcOptions round-trip mismatch");
    };
    VocRvcGpuOptionsV2 wire{};
    fill_rvc_gpu_request(original, wire, VOC_RVC_GPU_API_VERSION, input_ptrs.data(), input_ptrs.size());
    require(wire.struct_size == sizeof(VocRvcGpuOptionsV2) && wire.api_version == VOC_RVC_GPU_API_VERSION,
            "fill_rvc_gpu_request did not write the versioned header");
    require(wire.input_file_count == 2 && wire.input_files == input_ptrs.data(), "batch input list not filled");
    require(validate_rvc_gpu_convert_request(&wire, VOC_RVC_GPU_API_VERSION).has_value(),
            "filled v2 request failed validation");
    require_same(original, rvc_options_from_gpu_request(wire));

    // 第二次不同请求复用同一 wire 结构：不得残留上一次的批量列表/输出目录/控制参数。
    RvcOptions second;
    second.input_wav = "E:/single/in.wav";
    second.output_wav = "E:/single/out.wav";
    second.rvc_root = "E:/rvc";
    second.model_path = "E:/rvc/m.pth";
    second.index_path = "E:/rvc/i.index";
    second.pitch = -5;
    second.index_rate = 0.75F;
    second.protect = 0.33F;
    second.rms_mix = 1.0F;
    second.resample_sr = 0;
    second.sid = 0;
    second.f0_method = "rmvpe";
    second.output_format = 0;
    second.bitrate_kbps = 192;
    second.use_cuda = false;
    second.automatic_device = true;
    second.use_directml = false;
    second.device_index = 0;
    second.use_fp16 = false;
    second.fp16_mode = "auto";
    second.x_pad = -1;
    second.x_query = -1;
    second.x_center = -1;
    second.x_max = -1;
    second.seed = -1;
    second.batch = false;
    second.recursive = false;
    second.overwrite = true;
    second.output_dir.clear();
    second.input_files.clear();
    fill_rvc_gpu_request(second, wire, VOC_RVC_GPU_API_VERSION, nullptr, 0);
    const RvcOptions restored_second = rvc_options_from_gpu_request(wire);
    require_same(second, restored_second);
    require(restored_second.input_files.empty() && restored_second.output_dir.empty() && !restored_second.batch,
            "second request reused stale batch fields from the first request");

    // —— R04：汇总/逐项结果 → RvcOutcome 映射保留计数、产物路径与失败明细 ——
    VocRvcGpuBatchSummary summary{};
    summary.batch = 1;
    summary.total = 5;
    summary.ok = 2;
    summary.skipped = 1;
    summary.failed = 2;
    summary.cancelled = 0;
    RvcOutcome outcome;
    apply_rvc_gpu_summary(summary, outcome);
    require(outcome.batch && outcome.batch_total == 5 && outcome.batch_ok == 2 &&
                outcome.batch_skipped == 1 && outcome.batch_failed == 2 && !outcome.cancelled,
            "summary -> RvcOutcome counters were not preserved");
    const std::vector<RvcGpuItemResult> items = {
        {0, "in/a.wav", "out/a.wav", 0, ""},
        {1, "in/b.wav", "out/b.wav", 1, ""},
        {2, "in/c.wav", "out/c.wav", 2, "读取输入音频：损坏"},
        {3, "in/d.wav", "out/d.wav", 0, ""},
        {4, "in/e.wav", "out/e.wav", 2, ""},
    };
    apply_rvc_gpu_items(items, outcome);
    require(outcome.out_paths.size() == 2 && outcome.out_paths[0] == "out/a.wav" &&
                outcome.out_paths[1] == "out/d.wav",
            "item replay lost successful output paths/order");
    require(outcome.failures.size() == 2 && outcome.failures[0] == "in/c.wav：读取输入音频：损坏" &&
                outcome.failures[1] == "in/e.wav：未知错误",
            "item replay lost failure input/error details");
    RvcOutcome cancelled_outcome;
    VocRvcGpuBatchSummary cancelled_summary{};
    cancelled_summary.batch = 1;
    cancelled_summary.total = 4;
    cancelled_summary.ok = 1;
    cancelled_summary.skipped = 1;
    cancelled_summary.failed = 0;
    cancelled_summary.cancelled = 1;
    apply_rvc_gpu_summary(cancelled_summary, cancelled_outcome);
    require(cancelled_outcome.cancelled && cancelled_outcome.batch && cancelled_outcome.batch_total == 4 &&
                cancelled_outcome.batch_ok == 1 && cancelled_outcome.batch_skipped == 1 &&
                cancelled_outcome.batch_failed == 0,
            "cancelled batch summary not preserved");
    RvcOutcome single_outcome;
    VocRvcGpuBatchSummary single_summary{};
    single_summary.total = 1;
    single_summary.ok = 1;
    apply_rvc_gpu_summary(single_summary, single_outcome);
    require(!single_outcome.batch && single_outcome.batch_total == 1 && single_outcome.batch_ok == 1,
            "single-file summary counters not preserved");

    // —— R01：实时配置头部同样按版本/结构大小校验，旧布局/过小结构在任何设备操作前被拒绝 ——
    VocRvcRealtimeConfigC realtime{};
    realtime.struct_size = sizeof(VocRvcRealtimeConfigC);
    realtime.api_version = VOC_RVC_GPU_API_VERSION;
    require(validate_rvc_gpu_abi_header(realtime.api_version, realtime.struct_size,
                                        sizeof(VocRvcRealtimeConfigC), VOC_RVC_GPU_API_VERSION,
                                        "RVC 实时 GPU 插件").has_value(),
            "matching realtime config header was rejected");
    realtime.api_version = 1u;
    const auto rt_old = validate_rvc_gpu_abi_header(realtime.api_version, realtime.struct_size,
                                                    sizeof(VocRvcRealtimeConfigC), VOC_RVC_GPU_API_VERSION,
                                                    "RVC 实时 GPU 插件");
    require(!rt_old.has_value() && rt_old.error().contains("接口版本不兼容") &&
                rt_old.error().contains("必须与主程序同版本重建"),
            "old realtime config version must be rejected");
    const auto rt_small = validate_rvc_gpu_abi_header(VOC_RVC_GPU_API_VERSION,
                                                      sizeof(VocRvcRealtimeConfigC) - 4,
                                                      sizeof(VocRvcRealtimeConfigC), VOC_RVC_GPU_API_VERSION,
                                                      "RVC 实时 GPU 插件");
    require(!rt_small.has_value() && rt_small.error().contains("布局不兼容"),
            "realtime config with too-small struct_size must be rejected");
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
            !service.symbol<void*>("gsv_gpu_set_device_policy") || !service.symbol<void*>("gsv_gpu_actual_device") ||
            !service.symbol<void*>("gsv_train_api_version") || !service.symbol<void*>("gsv_train_run_v2") ||
            !service.symbol<void*>("gsv_train_run") || !service.symbol<void*>("gsv_prepare_dataset_gpu"))) return 1;
        if (backend == VOC_INFERENCE_RVC) {
            // R01：v2 入口与版本协商导出必须存在；旧导出必须已删除（旧宿主绑定阶段应失败）。
            if (!service.symbol<void*>("voc_rvc_gpu_convert_v2") ||
                !service.symbol<void*>("voc_rvc_gpu_api_version") ||
                service.symbol<void*>("voc_rvc_gpu_convert"))
                return 1;
        }
        if (backend == VOC_INFERENCE_RVC_REALTIME) {
            if (!service.symbol<void*>("voc_rvc_realtime_start_v2") ||
                !service.symbol<void*>("voc_rvc_gpu_api_version") ||
                service.symbol<void*>("voc_rvc_realtime_start"))
                return 1;
        }
        if (backend == VOC_INFERENCE_RVC_TRAINING && (!service.symbol<void*>("voc_rvc_train_gpu_run") ||
            !service.symbol<void*>("voc_rvc_train_gpu_run_v2") || !service.symbol<void*>("voc_rvc_train_gpu_devices") ||
            !service.symbol<void*>("voc_rvc_train_gpu_api_version") ||
            !service.symbol<void*>("voc_rvc_train_gpu_run_with_manifest"))) return 1;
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
    check_rvc_gpu_abi_contract();
    std::cout << "RVC GPU ABI v2, request round-trip, summary/item mapping rules passed.\n";
    std::cout << "Independent pages, latest result, failure, cancellation and waveform checks passed.\n";
}
