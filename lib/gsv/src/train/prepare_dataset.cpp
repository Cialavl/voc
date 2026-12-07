#include "train/prepare_dataset.hpp"
#include "train/hubert_decimator.hpp"
#include "model/hubert_cuda.hpp"
#include "pipeline/decoder_mix.hpp"
#include <gsv/data_tools.h>

#include "core/audio_decode.hpp"
#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/utf8.hpp"
#include "core/wav.hpp"
#include "frontend/data/gsvf.hpp"
#include "frontend/frontend.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"
#include "pipeline/infer_support.hpp"

#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/jit/passes/subgraph_rewrite.h>
#include <torch/library.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cwctype>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gsv::train {
namespace {

namespace fs = std::filesystem;
constexpr int kRate = 32000;

struct HubertAudio {
    using Mono = int (*)(const float*, int, int, unsigned, int, float*, int);
    using Decimate = bool (*)(const float*, size_t, float*, size_t);
    HMODULE module = LoadLibraryExW((core::executable_dir() / L"media" / L"gsv_hubert_audio.dll").c_str(),
        nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    Mono mono = module ? reinterpret_cast<Mono>(GetProcAddress(module, "gsv_hubert_mono32_v1")) : nullptr;
    Decimate decimate = module ? reinterpret_cast<Decimate>(GetProcAddress(module, "gsv_hubert_decimate_v1")) : nullptr;
    explicit operator bool() const { return mono && decimate; }
};

const HubertAudio& hubert_audio() {
    static const HubertAudio api;
    return api;
}

// High-gain CNHuBERT training inputs make the first convolution's per-channel
// variance sensitive to cancellation. Accumulate the moments before casting
// the normalized activations back to the model dtype.
torch::Tensor hubert_group_norm(const torch::Tensor& input, std::int64_t groups,
        const std::optional<torch::Tensor>& weight, const std::optional<torch::Tensor>& bias,
        double epsilon, bool cudnn_enabled) {
    if (input.is_cuda()) {
        if (input.scalar_type() != at::kHalf || !weight || !bias)
            return at::group_norm(input,groups,weight,bias,epsilon,cudnn_enabled);
        const auto batch = input.size(0), channels = input.size(1);
        const auto spatial = input.numel() / (batch * channels);
        const auto stats = at::native_group_norm(input.contiguous(),{}, {},batch,channels,spatial,groups,epsilon);
        // The reference CUDA kernel stores moments in the input dtype before
        // computing per-channel affine coefficients and the final multiply-add.
        const auto expand_stat = [&](const at::Tensor& stat) {
            return stat.to(at::kHalf).to(at::kFloat).reshape({batch,groups,1})
                .expand({batch,groups,channels / groups}).reshape({batch,channels,1});
        };
        const auto scale = expand_stat(std::get<2>(stats)) * weight->to(at::kFloat).reshape({1,channels,1});
        const auto offset = at::addcmul(bias->to(at::kFloat).reshape({1,channels,1}),-scale,expand_stat(std::get<1>(stats)));
        return at::addcmul(offset,scale,input.to(at::kFloat).reshape({batch,channels,spatial}))
            .reshape_as(input).to(at::kHalf);
    }
    const auto grouped = input.to(torch::kFloat64).reshape({input.size(0), groups, -1});
    auto [variance, mean] = torch::var_mean(grouped, {-1}, false, true);
    auto normalized = ((grouped - mean) * (variance + epsilon).rsqrt()).reshape_as(input);
    if (weight) normalized.mul_(weight->reshape({1,-1,1}));
    if (bias) normalized.add_(bias->reshape({1,-1,1}));
    return normalized.to(input.scalar_type());
}

TORCH_LIBRARY_FRAGMENT(gsv, library) {
    library.def("hubert_train_group_norm(Tensor input, int groups, Tensor? weight, Tensor? bias, float eps, bool cudnn_enabled) -> Tensor",
                &hubert_group_norm);
}

void configure_training_ssl(torch::jit::Module& module) {
    torch::jit::SubgraphRewriter rewrite;
    rewrite.RegisterRewritePattern(R"IR(graph(%x, %g, %w, %b, %eps, %cudnn):
        %out = aten::group_norm(%x, %g, %w, %b, %eps, %cudnn)
        return (%out))IR", R"IR(graph(%x, %g, %w, %b, %eps, %cudnn):
        %out = gsv::hubert_train_group_norm(%x, %g, %w, %b, %eps, %cudnn)
        return (%out))IR");
    for (const auto& child : module.modules())
        for (const auto& method : child.get_methods()) {
            auto graph = method.graph();
            rewrite.runOnGraph(graph);
        }
}

class DatasetStaging {
public:
    explicit DatasetStaging(const fs::path& output) : output_(fs::absolute(output)) {
        const auto parent = output_.parent_path();
        fs::create_directories(parent);
        static std::atomic<unsigned> nonce{0};
        do {
            work_ = parent / (L".gsv-prepare-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++nonce));
        } while (!fs::create_directory(work_));
    }
    ~DatasetStaging() {
        if (!work_.empty()) {
            std::error_code ignored;
            fs::remove_all(work_, ignored);
        }
    }
    DatasetStaging(const DatasetStaging&) = delete;
    DatasetStaging& operator=(const DatasetStaging&) = delete;

    const fs::path& work() const { return work_; }
    void publish() {
        if (!MoveFileExW(work_.c_str(), output_.c_str(), MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(GetLastError(), std::system_category(), "发布 V5 数据集目录");
        }
        work_.clear();
    }

private:
    fs::path output_, work_;
};

struct Entry {
    fs::path audio;
    std::string name;
    frontend::Lang language;
    std::string text;
};

struct Job {
    std::size_t line_no = 0;
    std::optional<Entry> entry;
    std::string error;
};

constexpr auto kReuseRecord = ".gsv-dataset-v1";

void record_field(std::string& record, std::string_view field) {
    record += std::to_string(field.size()) + ':';
    record += field;
}

void record_file(std::string& record, const fs::path& path) {
    record_field(record, std::to_string(fs::file_size(path)));
    record_field(record, std::to_string(fs::last_write_time(path).time_since_epoch().count()));
}

std::string artifact_record(const fs::path& directory, const std::vector<Job>& jobs) {
    std::string record;
    record_file(record, directory / "2-name2text.txt");
    record_file(record, directory / "6-name2semantic.tsv");
    for (const auto& job : jobs) {
        const auto& sample = job.entry.value();
        const auto wav = utf8::to_path(sample.name);
        const auto tensor = utf8::to_path(sample.name + ".pt");
        record_file(record, directory / "4-cnhubert" / tensor);
        record_file(record, directory / "5-wav32k" / wav);
        if (sample.language == frontend::Lang::zh) record_file(record, directory / "3-bert" / tensor);
    }
    return record;
}

std::string input_record(const PrepareDatasetOptions& options, const fs::path& models, const fs::path& data,
                         const std::vector<Job>& jobs, bool uses_half, bool native_hubert, std::stop_token stop) {
    std::string record = "GPT-SoVITS V5 prepared dataset v4\n";
    if (hubert_audio()) record_field(record, "libswresample-soxr-hq-v1");
    record_field(record, options.device);
    if (uses_half) record_field(record, "cuda-fp16");
    if (!options.shard_devices.empty()) {
        record_field(record, options.shard_devices);
        const char* bert_device = std::getenv("GSV_BERT_GPU");
        record_field(record, bert_device ? bert_device : "");
    }
    const auto add_file = [&](const fs::path& path) {
        record_field(record, utf8::to_utf8(fs::weakly_canonical(path)));
        record_file(record, path);
    };
    for (const auto* name : {"ssl.pt", "vq.pt", "bert.pt"}) add_file(models / name);
    if (native_hubert) add_file(model::HubertCuda::executable());
    if (!options.shard_devices.empty() && fs::is_regular_file(models / "bert_gpu.pt"))
        add_file(models / "bert_gpu.pt");
    std::vector<fs::path> data_files;
    for (const auto& entry : fs::recursive_directory_iterator(data)) {
        if (entry.is_regular_file()) data_files.push_back(entry.path());
    }
    std::ranges::sort(data_files);
    for (const auto& path : data_files) {
        if (stop.stop_requested()) return {};
        add_file(path);
    }
    for (const auto& job : jobs) {
        if (stop.stop_requested()) return {};
        if (!job.entry || !fs::is_regular_file(job.entry->audio)) return {};
        const auto& sample = *job.entry;
        record_field(record, sample.name);
        record_field(record, sample.text);
        record_field(record, std::to_string(static_cast<int>(sample.language)));
        add_file(sample.audio);
    }
    return record;
}

Entry parse_line(const std::string& line, const PrepareDatasetOptions& options) {
    const auto first = line.find('|');
    const auto second = first == line.npos ? line.npos : line.find('|', first + 1);
    const auto third = second == line.npos ? line.npos : line.find('|', second + 1);
    if (first == 0 || third == line.npos || line.find('|', third + 1) != line.npos) {
        throw std::invalid_argument("需要 音频|说话人|语种|文本");
    }
    auto audio = core::clean_input_path(utf8::to_path(line.substr(0, first)));
    const auto filename = audio.filename();
    auto name = utf8::to_utf8(filename);
    if (name.empty() || name == "." || name == ".." || name.find_first_of("\t:") != name.npos ||
        name.find('\0') != name.npos) {
        throw std::invalid_argument("音频文件名无效");
    }
    if (!options.audio_root.empty()) audio = options.audio_root / filename;
    else if (audio.is_relative() && !fs::is_regular_file(audio)) audio = options.input.parent_path() / audio;

    auto language = line.substr(second + 1, third - second - 1);
    for (auto& ch : language) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
    if (language == "jp") language = "ja";
    if (language != "zh" && language != "en" && language != "ja" && language != "ko" && language != "yue") {
        throw std::invalid_argument("训练清单语种需为 zh、en、ja、ko 或 yue");
    }
    auto text = line.substr(third + 1);
    if (text.empty()) throw std::invalid_argument("文本为空");
    std::ranges::replace(text, '%', '-');
    for (std::size_t pos = 0; (pos = text.find("￥", pos)) != text.npos; ++pos) text.replace(pos, 3, ",");
    return {std::move(audio), std::move(name), frontend::parse_supported_language(language), std::move(text)};
}

void write_bytes(const fs::path& path, std::span<const char> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) throw std::runtime_error("写入失败: " + utf8::to_utf8(path));
}

void write_tensor(const fs::path& path, const torch::Tensor& tensor) {
    const auto bytes = torch::jit::pickle_save(tensor);
    write_bytes(path, bytes);
}

std::string list_phones(const frontend::Chunk& chunk, const std::vector<std::string_view>& symbols) {
    std::string names;
    for (const auto id : chunk.phones) {
        if (id < 0 || static_cast<std::size_t>(id) >= symbols.size()) throw std::runtime_error("音素 ID 超出符号表");
        if (!names.empty()) names += ' ';
        names += symbols[id];
    }
    if (names.empty()) throw std::runtime_error("音素序列为空");
    return names;
}

std::string list_alignment(const frontend::Chunk& chunk, frontend::Lang lang) {
    if (lang != frontend::Lang::zh && lang != frontend::Lang::yue) return "None";
    std::string alignment = "[";
    for (const auto& segment : chunk.segments) {
        for (const auto phones : segment.word2ph) {
            if (alignment.size() != 1) alignment += ", ";
            alignment += std::to_string(phones);
        }
    }
    return alignment + "]";
}

std::string list_codes(torch::Tensor codes) {
    codes = codes.to(torch::kCPU, torch::kInt64).flatten().contiguous();
    if (codes.numel() == 0) throw std::runtime_error("语义序列为空");
    const auto* data = codes.data_ptr<std::int64_t>();
    std::string list;
    for (std::int64_t i = 0; i < codes.numel(); ++i) {
        if (i) list += ' ';
        list += std::to_string(data[i]);
    }
    return list;
}

std::pair<torch::Tensor, torch::Tensor> prepare_audio(const fs::path& path) {
    const auto& api = hubert_audio();
    torch::Tensor mono;
    if (api) {
        const auto audio = core::decode_audio_channels(path);
        if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty() ||
            audio.samples.size() % audio.channels != 0)
            throw std::runtime_error("训练音频格式无效");
        const auto frames = audio.samples.size() / audio.channels;
        if (frames > std::numeric_limits<int>::max()) throw std::runtime_error("训练音频过长");
        const auto capacity = (frames * std::uint64_t(kRate) + audio.sample_rate - 1) / audio.sample_rate + 64;
        if (capacity > std::numeric_limits<int>::max()) throw std::runtime_error("训练音频过长");
        mono = torch::empty({1, static_cast<std::int64_t>(capacity)}, torch::kFloat32);
        const int used = api.mono(audio.samples.data(), static_cast<int>(frames), audio.channels,
            audio.channel_mask, audio.sample_rate, mono.data_ptr<float>(), static_cast<int>(capacity));
        if (used < 0) throw std::runtime_error("训练音频单声道重采样失败");
        mono = mono.narrow(1, 0, used);
    } else {
        mono = pipeline::load_decoder_mono(path, kRate).reshape({1, -1});
    }
    if (mono.size(1) < 800 || !torch::isfinite(mono).all().item<bool>()) {
        throw std::runtime_error("训练音频过短或包含非有限样本");
    }
    const auto peak = mono.abs().max().item<float>();
    if (peak <= 0 || peak > 2.2f) throw std::runtime_error("训练音频峰值不在 (0, 2.2] 范围");
    // 2-get-hubert-wav32k.py uses two gain scales, one for PCM16 and one for CNHuBERT.
    const auto normalized = mono / peak;
    const auto pcm = normalized * (0.95 * 0.5 * 32768) + mono * (0.5 * 32768);
    const auto hu = normalized * (0.95 * 0.5 * 1145.14) + mono * (0.5 * 1145.14);
    auto input16 = torch::empty({1, (hu.numel() + 1) / 2}, hu.options());
    if (api) {
        if (!api.decimate(hu.data_ptr<float>(), hu.numel(), input16.data_ptr<float>(), input16.numel()))
            throw std::runtime_error("HuBERT 16 kHz 重采样失败");
    } else {
        constexpr auto radius = static_cast<std::int64_t>(kHubertDecimator.size() - 1);
        auto padded = torch::constant_pad_nd(hu, {radius, radius}, 0).contiguous();
        const auto* source = padded.data_ptr<float>() + radius;
        auto* destination = input16.data_ptr<float>();
        for (std::int64_t i = 0; i < input16.numel(); ++i) {
            const auto* center = source + 2 * i;
            double value = kHubertDecimator[0] * center[0];
            for (std::int64_t tap = 1; tap <= radius; ++tap)
                value += static_cast<double>(kHubertDecimator[tap]) * (center[-tap] + center[tap]);
            destination[i] = static_cast<float>(value);
        }
    }
    auto pcm16 = torch::remainder(pcm.trunc() + 32768, 65536).sub_(32768).div_(32768).contiguous();
    return {input16, std::move(pcm16)};
}

}  // namespace

PrepareDatasetResult run_prepare_dataset(const PrepareDatasetOptions& requested, std::stop_token stop,
    const std::function<void(const DatasetProgress&)>& progress) {
    if (stop.stop_requested()) return {.cancelled = true};
    auto options = requested;
    options.input = core::clean_input_path(options.input);
    options.audio_root = core::clean_input_path(options.audio_root);
    if (options.input.empty() || options.output.empty() || (options.device != "cpu" && options.device != "cuda")) {
        throw std::invalid_argument("--prepare-dataset 需要 --input、--out，设备为 cpu 或 cuda");
    }
    std::ifstream input(options.input, std::ios::binary);
    if (options.input.extension() != ".list") log::warn("请填入正确的 List 路径：{}", utf8::to_utf8(options.input));
    if (!options.audio_root.empty() && !fs::is_directory(options.audio_root))
        log::warn("请填入正确的音频文件夹路径：{}", utf8::to_utf8(options.audio_root));
    const bool output_exists = fs::exists(options.output);
    if (!input || (output_exists && !options.reuse_existing)) {
        throw std::invalid_argument("需要可读清单和一个新输出目录");
    }
    const auto models = options.models.empty() ? core::default_models_dir("v5turbo") : options.models;
    const auto data = options.data.empty() ? core::default_models_dir("frontend") : options.data;
    // ---- 第一阶段：顺序预扫描（解析 + 重复文件名校验），保证错误口径与单线程一致 ----
    std::vector<Job> jobs;
    std::unordered_set<std::string> seen_names;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(input, line)) {
        if (stop.stop_requested()) return {.cancelled = true};
        if (++line_no == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        Job job;
        job.line_no = line_no;
        try {
            job.entry = parse_line(line, options);
            if (jobs.empty() && !fs::is_regular_file(job.entry->audio))
                log::warn("首条训练音频路径错误：{}", utf8::to_utf8(job.entry->audio));
            auto key = job.entry->audio.filename().wstring();
            std::ranges::transform(key, key.begin(), [](wchar_t c) { return std::towlower(c); });
            if (!seen_names.insert(utf8::to_utf8(fs::path(key))).second) {
                throw std::runtime_error("重复文件名: " + job.entry->name);
            }
        } catch (const std::exception& error) {
            job.entry.reset();
            job.error = error.what();
        }
        jobs.push_back(std::move(job));
    }
    if (input.bad() || jobs.empty()) throw std::runtime_error("清单读取失败或没有可用训练样本");
    if (progress) progress({.total = jobs.size()});
    if (stop.stop_requested()) return {.cancelled = true};
    const bool sharded = !options.shard_devices.empty();
    std::string_view list = sharded ? options.shard_devices : options.device;
    const bool numeric = list.find_first_not_of("0123456789-") == list.npos;
    std::vector<torch::Device> devices;
    for (;;) {
        const auto sep = list.find(numeric ? '-' : ',');
        std::string id(list.substr(0, sep));
        if (id.empty()) throw std::invalid_argument("分片列表缺少设备");
        if (numeric) id = "cuda:" + id;
        if (id != "cpu" && id != "cuda" && !id.starts_with("cuda:"))
            throw std::invalid_argument("数据准备不支持的设备：" + id);
        auto device = torch::Device(id == "cuda" ? "cuda:0" : id);
        devices.push_back(device);
        if (sep == list.npos) break;
        list.remove_prefix(sep + 1);
    }
    const bool uses_cuda = std::ranges::any_of(devices, [](const torch::Device& device) { return device.is_cuda(); });
    const bool uses_half = options.cuda_half && uses_cuda;
    const bool native_hubert = uses_cuda && fs::is_regular_file(model::HubertCuda::executable());
    std::string identity;
    if (options.reuse_existing) identity = input_record(options, models, data, jobs, uses_half, native_hubert, stop);
    if (stop.stop_requested()) return {.cancelled = true};
    if (output_exists) {
        std::ifstream saved(options.output / kReuseRecord, std::ios::binary);
        if (saved && !identity.empty()) {
            const std::string record((std::istreambuf_iterator<char>(saved)), {});
            try {
                if (record == identity + artifact_record(options.output, jobs)) {
                    log::info("复用完整数据集，跳过 {} 条样本的重复处理", jobs.size());
                    return {.succeeded = jobs.size(), .output = options.output, .reused = true};
                }
            } catch (const fs::filesystem_error&) {
                // Missing or inaccessible artifacts cannot be reused.
            }
        }
        throw std::invalid_argument("已有数据集与当前输入不一致或产物不完整，请使用新的实验名称");
    }
    model::initialize();
    const torch::InferenceMode guard;
    for (const auto& device : devices) {
        if (device.is_cuda() && (!torch::cuda::is_available() || device.index() >= torch::cuda::device_count()))
            throw std::invalid_argument("CUDA 设备不存在：" + device.str());
    }
    frontend::Frontend text_frontend;
    frontend::Options frontend_options;
    frontend_options.data_dir = data;
    if (const auto error = frontend::Frontend::create(std::move(frontend_options), &text_frontend)) {
        throw std::runtime_error("前端加载失败: " + error->message);
    }
    frontend::data::GsvfFile symbol_file;
    if (const auto error = frontend::data::GsvfFile::open(data / "symbols.bin", &symbol_file)) {
        throw std::runtime_error("打开 symbols.bin 失败: " + error->message);
    }
    const auto symbols = symbol_file.string_pool("symbols");
    if (stop.stop_requested()) return {.cancelled = true};
    struct RetryModel { std::once_flag init; model::ScriptModule ssl; };
    struct Modules {
        model::ScriptModule ssl, vq, bert;
        std::unique_ptr<RetryModel> retry;
        std::unique_ptr<model::HubertCuda> cuda_ssl;
    };
    std::vector<Modules> modules;
    for (const auto& device : devices) {
        if (stop.stop_requested()) return {.cancelled = true};
        const bool half = device.is_cuda() && options.cuda_half;
        model::ScriptModule ssl;
        std::unique_ptr<model::HubertCuda> cuda_ssl;
        if (native_hubert && device.is_cuda()) {
            cuda_ssl = std::make_unique<model::HubertCuda>(models / "ssl.pt", device.index(), half);
            log::info("HuBERT CUDA 使用原生 LibTorch 2.7.1/cu128");
        } else {
            ssl = model::ScriptModule::load(models / "ssl.pt");
            configure_training_ssl(ssl.module());
            ssl.to_device(device);
            if (half) ssl.to_half();
        }
        if (stop.stop_requested()) return {.cancelled = true};
        auto vq = model::ScriptModule::load(models / "vq.pt");
        if (stop.stop_requested()) return {.cancelled = true};
        auto bert = pipeline::load_bert_module({.cpu_path = models / "bert.pt", .gpu_path = models / "bert_gpu.pt",
            .use_cuda = sharded && device.is_cuda(), .device_index = device.is_cuda() ? device.index() : 0});
        vq.to_device(device);
        if (half) vq.to_half();
        log::info("数据分片 {}：HuBERT/VQ={} {}，BERT={}", modules.size(), device.str(), half ? "fp16" : "fp32", bert.note);
        modules.push_back({std::move(ssl), std::move(vq), std::move(bert.module),
                           half ? std::make_unique<RetryModel>() : nullptr, std::move(cuda_ssl)});
    }

    DatasetStaging staging(options.output);
    const auto& work = staging.work();
    for (const auto* dir : {"3-bert", "4-cnhubert", "5-wav32k"}) fs::create_directory(work / dir);

    // ---- 第二阶段：内置并行处理（官方 webui.py:783-1249 每卡一进程分片；C++ 用线程级并行）----
    // 每个样本的产物（4-cnhubert / 3-bert / 5-wav32k）与该样本一一对应、互不共享，
    // 因此并行写盘与串行逐字节一致；表格行按输入顺序在第三阶段统一拼接。
    struct Outcome {
        std::vector<fs::path> created;
        std::string name;
        std::string text_row;
        std::string semantic_row;
        std::string error;
    };
    std::vector<Outcome> outcomes(jobs.size());
    std::atomic<std::size_t> next{0};
    std::atomic<bool> abort_workers{false};
    std::mutex report_mutex;
    std::exception_ptr progress_error;
    PrepareDatasetResult result;
    const auto report = [&](const Job& job, const Outcome& outcome) {
        std::scoped_lock lock(report_mutex);
        if (outcome.error.empty()) ++result.succeeded;
        else ++result.failed;
        if (!progress || progress_error) return;
        try {
            progress({result.succeeded + result.failed, jobs.size(), job.line_no, outcome.name, outcome.error});
        } catch (...) {
            progress_error = std::current_exception();
            abort_workers.store(true, std::memory_order_relaxed);
        }
    };
    const auto worker = [&](size_t worker_index) {
        const torch::InferenceMode worker_guard;
        const size_t shard = sharded ? worker_index : 0;
        auto& [ssl, vq, bert, retry, cuda_ssl] = modules[shard];
        const auto& device = devices[shard];
        const auto dtype = retry ? torch::kFloat16 : torch::kFloat32;
        size_t next_for_shard = shard;
        while (!stop.stop_requested() && !abort_workers.load(std::memory_order_relaxed)) {
            const auto index = sharded ? next_for_shard : next.fetch_add(1, std::memory_order_relaxed);
            if (index >= jobs.size()) return;
            next_for_shard += devices.size();
            Job& job = jobs[index];
            Outcome& outcome = outcomes[index];
            if (!job.entry.has_value()) {
                outcome.error = job.error;
                report(job, outcome);
                continue;
            }
            const Entry& sample = *job.entry;
            outcome.name = sample.name;
            try {
                frontend::Chunk chunk;
                if (const auto error = text_frontend.process_training_text(sample.text, sample.language, &chunk)) {
                    throw std::runtime_error("训练文本前端失败: " + error->message);
                }
                auto [wave16, wave32] = prepare_audio(sample.audio);
                if (stop.stop_requested()) return;
                auto feature = cuda_ssl ? cuda_ssl->forward(wave16) : ssl.forward({wave16.to(device, dtype)});
                if (stop.stop_requested()) return;
                if (retry && torch::isnan(feature).any().item<bool>()) {
                    // Upstream promotes its already-rounded half weights for the retry.
                    log::warn("{} 的半精度 HuBERT 出现 NaN，使用 fp32 重试", sample.name);
                    if (cuda_ssl) feature = cuda_ssl->forward(wave16, true);
                    else {
                        std::call_once(retry->init, [&] {
                            retry->ssl = model::ScriptModule::load(models / "ssl.pt");
                            retry->ssl.to_half().to_dtype(torch::kFloat32).to_device(device);
                        });
                        feature = retry->ssl.forward({wave16.to(device)});
                    }
                }
                if (!torch::isfinite(feature).all().item<bool>()) throw std::runtime_error("HuBERT 返回非有限值");
                const auto tensor_name = utf8::to_path(sample.name + ".pt");
                const auto feature_path = work / "4-cnhubert" / tensor_name;
                if (fs::exists(feature_path)) throw std::runtime_error("输出文件名冲突: " + sample.name);
                outcome.created.push_back(feature_path);
                write_tensor(feature_path, feature.to(torch::kCPU).contiguous());
                if (sample.language == frontend::Lang::zh) {
                    const auto bert_path = work / "3-bert" / tensor_name;
                    outcome.created.push_back(bert_path);
                    write_tensor(bert_path, pipeline::build_text_feature(chunk, bert).bert.t().contiguous());
                }
                if (stop.stop_requested()) return;
                const auto wav_path = work / "5-wav32k" / utf8::to_path(sample.name);
                outcome.created.push_back(wav_path);
                const auto samples =
                    std::span<const float>(wave32.data_ptr<float>(), static_cast<std::size_t>(wave32.numel()));
                core::write_wav_pcm16(wav_path, samples, samples.size(), {kRate, 1});
                outcome.text_row = std::format("{}\t{}\t{}\t{}\n", sample.name, list_phones(chunk, symbols),
                                               list_alignment(chunk, sample.language), chunk.norm_text);
                outcome.semantic_row = std::format("{}\t{}\n", sample.name, list_codes(vq.forward({feature.to(device, dtype)})));
            } catch (const std::exception& error) {
                std::error_code ignored;
                for (const auto& file : outcome.created) fs::remove(file, ignored);
                outcome.created.clear();
                outcome.error = error.what();
            }
            if (stop.stop_requested()) return;
            report(job, outcome);
        }
    };
    const int workers = sharded ? static_cast<int>(devices.size()) : std::clamp(options.n_process, 1, 16);
    log::info("数据准备：{} 行，{} 个工作线程，{} 个设备分片", jobs.size(), workers, devices.size());
    std::vector<std::jthread> threads;
    threads.reserve(static_cast<std::size_t>(workers - 1));
    try {
        for (int i = 1; i < workers; ++i) threads.emplace_back(worker, i);
    } catch (...) {
        abort_workers.store(true, std::memory_order_relaxed);
        throw;
    }
    worker(0);
    for (auto& thread : threads) thread.join();
    if (progress_error) std::rethrow_exception(progress_error);
    if (stop.stop_requested()) {
        result.cancelled = true;
        return result;
    }

    // ---- 第三阶段：按输入顺序汇总（产物逐字节一致，日志顺序也固定）----
    std::string text_table;
    std::string semantic_table = "item_name\tsemantic_audio\n";
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        if (outcomes[i].error.empty()) {
            text_table += outcomes[i].text_row;
            semantic_table += outcomes[i].semantic_row;
            log::info("已准备 {}", outcomes[i].name);
        } else {
            log::error("清单第 {} 行: {}", jobs[i].line_no, outcomes[i].error);
        }
    }
    if (result.succeeded == 0) throw std::runtime_error("清单读取失败或没有可用训练样本");
    write_bytes(work / "2-name2text.txt", text_table);
    write_bytes(work / "6-name2semantic.tsv", semantic_table);
    if (result.failed == 0 && !identity.empty()) {
        const auto final_identity = input_record(options, models, data, jobs, uses_half, native_hubert, stop);
        if (stop.stop_requested()) return {.cancelled = true};
        if (final_identity != identity) throw std::runtime_error("数据准备期间输入文件已改变，请重新运行");
        identity += artifact_record(work, jobs);
        write_bytes(work / kReuseRecord, identity);
    }
    if (stop.stop_requested()) {
        result.cancelled = true;
        return result;
    }
    staging.publish();
    result.output = options.output;
    log::info("数据准备完成: {} 条成功 / {} 条失败", result.succeeded, result.failed);
    return result;
}

void print_prepare_dataset_usage() {
    std::println("  gsv_infer --prepare-dataset --input <标注.list> --out <新数据目录>");
    std::println("      [--audio-root <目录>] [--models <V5 模型目录>] [--data-dir <前端目录>] [--device cpu|cuda]");
    std::println("      [--n-process 2] 单设备线程数；[--shard-devices 0-1] 每个卡号一个分片，也支持 cpu,cuda:0");
    std::println("      [--reuse-existing]  仅当输入和产物匹配时复用本命令生成的完整数据集");
    std::println("      [--fp16 auto|on|off]  默认在 CUDA 上使用半精度，CPU 使用 fp32");
}

int run_prepare_dataset_cli(std::span<char*> args) {
    try {
        PrepareDatasetOptions options;
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string_view flag = args[i];
            if (flag == "--help" || flag == "-h") {
                print_prepare_dataset_usage();
                return 0;
            }
            if (flag == "--reuse-existing") {
                options.reuse_existing = true;
                continue;
            }
            if (++i == args.size()) throw std::invalid_argument(std::format("{} 需要一个值", flag));
            const std::string_view value = args[i];
            if (flag == "--input") options.input = utf8::to_path(value);
            else if (flag == "--out") options.output = utf8::to_path(value);
            else if (flag == "--audio-root") options.audio_root = utf8::to_path(value);
            else if (flag == "--models") options.models = utf8::to_path(value);
            else if (flag == "--data-dir") options.data = utf8::to_path(value);
            else if (flag == "--device") options.device = value;
            else if (flag == "--fp16") {
                if (value != "auto" && value != "on" && value != "off")
                    throw std::invalid_argument("--fp16 需要 auto、on 或 off");
                options.cuda_half = value != "off";
            }
            else if (flag == "--shard-devices") {
                if (value.empty()) throw std::invalid_argument("分片设备不能为空");
                options.shard_devices = value;
            }
            else if (flag == "--n-process") {
                const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), options.n_process);
                if (error != std::errc{} || end != value.data() + value.size() || options.n_process < 1 ||
                    options.n_process > 16) {
                    throw std::invalid_argument("--n-process 需要 1 到 16 之间的整数");
                }
            } else throw std::invalid_argument(std::format("未知数据准备参数: {}", flag));
        }
        const auto result = run_prepare_dataset(options);
        return result.failed ? 1 : 0;
    } catch (const std::invalid_argument& error) {
        log::error("{}", error.what());
        return 2;
    } catch (const std::exception& error) {
        log::error("数据准备失败: {}", error.what());
        return 1;
    }
}

}  // namespace gsv::train
