// rvc_worker —— 原生 C++ VST worker：替换 RVCRealtimeVST/worker/rvc_worker.py。
//
// 命令行与 Python worker 完全一致：
//   rvc_worker.exe --map <共享内存名> --request <事件名> --response <事件名> --config <json>
//
// 协议见 include/rvc/worker/protocol.hpp（偏移与 rvc_worker.py / WorkerClient.cpp 一致）。
// 音频块通过共享内存传递；状态/参数/耗时通过固定偏移；异常写 <config>.log 并把状态置 Error。

#include "rvc/core/build_info.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/realtime.hpp"
#include "rvc/worker/protocol.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif
#ifdef RVC_WITH_CUDA
#include <torch/cuda.h>
#endif

namespace {

struct Arguments {
    std::string map_name;
    std::string request_name;
    std::string response_name;
    std::string config_path;
};

/// 测试专用噪声源：按序返回 noise_0.bin / noise_1.bin ...（复现 Python 参考序列）。
class ReferenceNoiseProvider final : public rvc::pipeline::NoiseProvider {
 public:
    static std::unique_ptr<ReferenceNoiseProvider> load(const std::filesystem::path& directory) {
        auto reference = rvc::io::load_reference_set(directory);
        if (!reference) {
            throw std::runtime_error("load noise reference: " + reference.error());
        }
        auto provider = std::make_unique<ReferenceNoiseProvider>();
        std::vector<int> indices;
        for (const auto& entry : reference->tensors) {
            if (entry.first.rfind("noise_", 0) == 0) {
                indices.push_back(std::stoi(entry.first.substr(6)));
            }
        }
        std::ranges::sort(indices);
        for (const int index : indices) {
            provider->noise_.push_back(reference->tensors.at("noise_" + std::to_string(index)));
        }
        return provider;
    }

    torch::Tensor randn_like(const torch::Tensor& tensor) override {
        if (suspended_) {
            // prewarm 期间不消耗参考序列（prewarm 结束会把流式状态清零）
            return torch::zeros_like(tensor);
        }
        if (next_ >= noise_.size()) {
            throw std::runtime_error("noise reference exhausted");
        }
        auto value = noise_[next_++].to(tensor.device()).to(tensor.scalar_type());
        if (value.sizes() != tensor.sizes()) {
            throw std::runtime_error("noise reference shape mismatch at index " + std::to_string(next_ - 1));
        }
        return value;
    }

    std::size_t remaining() const { return noise_.size() - next_; }
    void suspend() { suspended_ = true; }
    void resume() { suspended_ = false; }

 private:
    std::vector<torch::Tensor> noise_;
    std::size_t next_ = 0;
    bool suspended_ = false;
};

std::optional<Arguments> parse_arguments(int argc, char** argv) {
    Arguments arguments;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--map") {
            arguments.map_name = value;
        } else if (flag == "--request") {
            arguments.request_name = value;
        } else if (flag == "--response") {
            arguments.response_name = value;
        } else if (flag == "--config") {
            arguments.config_path = value;
        } else {
            return std::nullopt;
        }
    }
    if (arguments.map_name.empty() || arguments.request_name.empty() ||
        arguments.response_name.empty() || arguments.config_path.empty()) {
        return std::nullopt;
    }
    return arguments;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const auto arguments = parse_arguments(argc, argv);
    if (!arguments) {
        std::println(stderr,
                     "usage: rvc_worker --map <name> --request <name> --response <name> --config <json>");
        return 2;
    }

    std::optional<rvc::worker::SharedBlock> block;
    std::optional<rvc::worker::NamedEvent> request_event;
    std::optional<rvc::worker::NamedEvent> response_event;
    rvc::worker::SharedBlock* raw_block = nullptr;
    rvc::worker::NamedEvent* raw_response = nullptr;

    try {
        auto opened_block = rvc::worker::SharedBlock::open(arguments->map_name);
        if (!opened_block) {
            throw std::runtime_error("open map: " + opened_block.error());
        }
        auto opened_request = rvc::worker::NamedEvent::open(arguments->request_name);
        if (!opened_request) {
            throw std::runtime_error("open request event: " + opened_request.error());
        }
        auto opened_response = rvc::worker::NamedEvent::open(arguments->response_name);
        if (!opened_response) {
            throw std::runtime_error("open response event: " + opened_response.error());
        }
        block.emplace(std::move(*opened_block));
        request_event.emplace(std::move(*opened_request));
        response_event.emplace(std::move(*opened_response));
        raw_block = &*block;
        raw_response = &*response_event;
        auto& request = *request_event;

        if (!block->verify_header()) {
            throw std::runtime_error("RVC VST protocol mismatch");
        }
        block->set_status(rvc::worker::Status::Loading);
        block->set_status_text("Loading model (native C++)");

        auto config_result = rvc::worker::load_engine_config(arguments->config_path);
        if (!config_result) {
            throw std::runtime_error(config_result.error());
        }
        const rvc::worker::EngineConfig config = std::move(*config_result);
        const auto root = rvc::core::utf8_path(config.rvc_root);

        auto load_checkpoint = [](const std::filesystem::path& path) {
            auto checkpoint = rvc::io::load_checkpoint(path);
            if (!checkpoint) {
                throw std::runtime_error("load_checkpoint " + path.string() + ": " + checkpoint.error());
            }
            return std::move(*checkpoint);
        };

        auto synthesizer_checkpoint = load_checkpoint(rvc::core::utf8_path(config.model_path));
        auto synthesizer_result = rvc::models::Synthesizer::load(synthesizer_checkpoint);
        if (!synthesizer_result) {
            throw std::runtime_error("Synthesizer::load: " + synthesizer_result.error());
        }
        auto synthesizer = std::move(*synthesizer_result);

        auto hubert_checkpoint = load_checkpoint(root / "assets" / "hubert_base" / "pytorch_model.bin");
        auto hubert_result = rvc::models::HubertModel::load(
            hubert_checkpoint, root / "assets" / "hubert_base" / "config.json");
        if (!hubert_result) {
            throw std::runtime_error("HubertModel::load: " + hubert_result.error());
        }
        auto hubert = std::move(*hubert_result);

        auto rmvpe_checkpoint = load_checkpoint(root / "assets" / "rmvpe" / "rmvpe.pt");
        auto rmvpe_result = rvc::models::Rmvpe::load(rmvpe_checkpoint);
        if (!rmvpe_result) {
            throw std::runtime_error("Rmvpe::load: " + rmvpe_result.error());
        }
        auto rmvpe = std::move(*rmvpe_result);

        std::shared_ptr<const rvc::index::FaissIndex> index;
        if (!config.index_path.empty() && std::filesystem::exists(rvc::core::utf8_path(config.index_path))) {
            auto loaded_index = rvc::index::FaissIndex::load(rvc::core::utf8_path(config.index_path));
            if (!loaded_index) {
                throw std::runtime_error("FaissIndex::load: " + loaded_index.error());
            }
            index = std::move(*loaded_index);
        }

        torch::Device device(torch::kCPU);
        bool use_fp16 = false;
        bool use_cuda_graphs = false;
        const bool want_dml = config.device.starts_with("dml");
        const bool want_cuda = config.device == "cuda" || config.device.starts_with("cuda:");
        if (!want_dml && !want_cuda && config.device != "cpu" && config.device != "auto")
            throw std::invalid_argument("worker device 需要 auto、cpu、cuda:N 或 dml:N");
        std::shared_ptr<rvc::models::dml::DmlBackend> dml;
        if (want_dml) {
            auto index = rvc::models::dml::parse_adapter(config.device);
            if (!index || rvc::models::dml::adapter_name(*index).empty())
                throw std::invalid_argument("DirectML 设备无效：" + config.device);
            rvc::models::dml::DmlOptions options;
            options.adapter_index = *index;
            options.rvc_root = root;
            auto loaded = rvc::models::dml::DmlBackend::load_features(options, true, true);
            if (!loaded) throw std::runtime_error(loaded.error());
            if ((*loaded)->info().execution_provider != "dml") throw std::runtime_error("DirectML 执行提供程序不可用");
            dml = std::move(*loaded);
        }
#ifdef RVC_WITH_CUDA
        if ((config.device == "auto" || want_cuda) && torch::cuda::is_available()) {
            device = config.device == "auto" || config.device == "cuda"
                ? torch::Device(torch::kCUDA, 0) : torch::Device(config.device);
            if (device.index() < 0 || device.index() >= torch::cuda::device_count())
                throw std::invalid_argument("CUDA 设备无效：" + config.device);
            const bool env_disable_fp16 = [] {
                char buffer[8] = {};
                return GetEnvironmentVariableA("RVC_WORKER_DISABLE_FP16", buffer, 8) > 0;
            }();
            const bool env_disable_graphs = [] {
                char buffer[8] = {};
                return GetEnvironmentVariableA("RVC_WORKER_DISABLE_CUDA_GRAPH", buffer, 8) > 0;
            }();
            use_fp16 = config.use_fp16 && !env_disable_fp16;
            use_cuda_graphs = config.use_cuda_graphs && !env_disable_graphs;
        }
#endif
        if (want_cuda && !device.is_cuda()) throw std::runtime_error("请求的 CUDA 设备不可用");
        if (device.is_cuda()) {
            const auto model_dtype = use_fp16 ? torch::kHalf : torch::kFloat32;
            synthesizer->to(device, model_dtype);
            hubert->to(device, model_dtype);
            rmvpe->to(device, model_dtype);
        }
        std::println("[rvc_worker] {} | device={} fp16={} cuda_graphs={}", rvc::build_summary(),
                     dml ? config.device : device.str(), use_fp16, use_cuda_graphs);

        rvc::pipeline::RealtimeConfig realtime_config;
        realtime_config.sample_rate = config.sample_rate;
        realtime_config.block_ms = config.block_ms;
        realtime_config.crossfade_ms = config.crossfade_ms;
        realtime_config.extra_ms = config.extra_ms;
        realtime_config.device = device;
        realtime_config.directml_features = std::move(dml);
        realtime_config.use_cuda_graphs = use_cuda_graphs;
        realtime_config.index = std::move(index);
        realtime_config.fcpe_path = root / "assets" / "fcpe" / "fcpe.pt";

        std::unique_ptr<ReferenceNoiseProvider> reference_noise;
        if (!config.noise_reference_dir.empty()) {
            reference_noise = ReferenceNoiseProvider::load(config.noise_reference_dir);
            std::println("[rvc_worker] 使用参考噪声（测试模式）：{} 个", reference_noise->remaining());
        }

        rvc::pipeline::RealtimeEngine engine(*hubert, *synthesizer, *rmvpe, realtime_config,
                                             reference_noise.get());
        block->set_status(rvc::worker::Status::Loading);
        block->set_status_text("Prewarming");
        if (reference_noise) {
            reference_noise->suspend();
        }
        engine.prewarm();
        if (reference_noise) {
            reference_noise->resume();
        }

        block->set_status_text(std::format("Ready (native C++, {}, {}, {})", want_dml ? config.device : device.str(),
                                          use_fp16 ? "FP16" : "FP32",
                                          engine.using_cuda_graphs() ? "CUDA Graph" : "eager"));
        block->set_status(rvc::worker::Status::Ready);
        std::println("[rvc_worker] ready: block={} frames, latency={} frames", engine.block_frame(),
                     engine.latency_frames());

        uint32_t last_sequence = 0;
        while (true) {
            if (!request.wait(1000)) {
                continue;
            }
            if (block->status() == rvc::worker::Status::Stop) {
                break;
            }
            const uint32_t sequence = block->sequence();
            if (sequence == last_sequence) {
                continue;
            }
            const uint32_t frames = block->frames();
            if (frames == 0 || frames > rvc::worker::kMaxFrames) {
                throw std::runtime_error("invalid frame count: " + std::to_string(frames));
            }
            const auto params = block->params();
            rvc::pipeline::RealtimeParams realtime_params;
            realtime_params.pitch = params.pitch;
            realtime_params.formant = params.formant;
            realtime_params.index_rate = params.index_rate;
            realtime_params.rms_mix = params.rms_mix;
            realtime_params.threshold = params.threshold;
            realtime_params.f0_method = params.f0_method;

            const auto started = std::chrono::steady_clock::now();
            engine.process(block->input(), block->output(), frames, realtime_params);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - started)
                                          .count();
            block->set_infer_ms(static_cast<float>(elapsed_ms));
            block->set_response_sequence(sequence);
            block->set_status(rvc::worker::Status::Ready);
            raw_response->set();
            last_sequence = sequence;
        }
        return 0;
    } catch (const std::exception& error) {
        const std::string message = std::string{"rvc_worker failed: "} + error.what();
        std::println(stderr, "[rvc_worker] {}", message);
        try {
            std::ofstream log(arguments->config_path + ".log", std::ios::app);
            log << message << std::endl;
        } catch (...) {
        }
        if (raw_block != nullptr) {
            try {
                raw_block->set_status(rvc::worker::Status::Error);
                raw_block->set_status_text(message.substr(0, rvc::worker::kStatusTextBytes - 1));
            } catch (...) {
            }
        }
        if (raw_response != nullptr) {
            try {
                raw_response->set();
            } catch (...) {
            }
        }
        return 1;
    }
}
