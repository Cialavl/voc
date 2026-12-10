// test_worker.cpp —— rvc_worker.exe 的端到端 IPC 测试（真实子进程）。
//
// 流程：本进程创建共享内存/命名事件 → 写 worker config → CreateProcessW 启动 rvc_worker.exe
//       → 等 Ready → 按 rvc_cpp/out/ref/realtime 的输入块发送 → 收集输出/延迟 → Stop → 校验退出。
//
// 参考输出由源项目 worker 离线生成。CUDA FP16 参考要求原生 worker 同样使用 FP16。

#include "rvc/io/reference_tensor.hpp"
#include "rvc/worker/protocol.hpp"
#include "test_util.hpp"

#include <boost/json.hpp>
#include <torch/torch.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

constexpr const char* kDefaultReferenceDir = "rvc_cpp/out/ref/realtime";
constexpr const char* kDefaultWorkerExe = "rvc_cpp/out/bin/rvc_worker.exe";

/// 参考目录（默认 rvc_cpp/out/ref/realtime）；RVC_RT_REF_DIR 可覆盖（如 pm 参考目录）。
std::string reference_dir() {
    if (const char* env = std::getenv("RVC_RT_REF_DIR"); env != nullptr && *env != '\0') {
        return env;
    }
    return kDefaultReferenceDir;
}

/// worker 可执行文件（默认 RVC 仓库布局的 rvc_cpp/out/bin/rvc_worker.exe）；
/// RVC_WORKER_EXE 可覆盖（voc 构建产物 out/bin/rvc_worker.exe）。
std::string worker_executable() {
    if (const char* env = std::getenv("RVC_WORKER_EXE"); env != nullptr && *env != '\0') {
        return env;
    }
    return kDefaultWorkerExe;
}

std::string read_text_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

std::string quote_arg(const std::string& text) {
    return "\"" + text + "\"";
}

std::string temp_path(const std::string& suffix) {
    wchar_t buffer[32768];
    const DWORD length = GetTempPathW(static_cast<DWORD>(std::size(buffer)), buffer);
    std::wstring directory(buffer, length > 0 ? length : 0);
    std::wstring path = directory + L"rvc_cpp_worker_test_" + std::to_wstring(GetCurrentProcessId()) +
                        std::wstring(suffix.begin(), suffix.end());
    return std::string(path.begin(), path.end());
}

std::string wide_to_utf8(const std::wstring& text) {
    if (text.empty()) {
        return {};
    }
    const int length = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), length, nullptr, nullptr);
    if (!out.empty() && out.back() == '\0') {
        out.pop_back();
    }
    return out;
}

// JSON 字符串里的 Windows 路径统一用正斜杠
std::string json_path(const std::filesystem::path& path) {
    std::string text = std::filesystem::absolute(path).string();
    for (auto& ch : text) {
        if (ch == '\\') {
            ch = '/';
        }
    }
    return text;
}

struct WorkerProcess {
    HANDLE process = nullptr;
    std::string config_path;
    rvc::worker::SharedBlock* block = nullptr;
    rvc::worker::NamedEvent* request = nullptr;
    rvc::worker::NamedEvent* response = nullptr;

    ~WorkerProcess() {
        if (process != nullptr) {
            CloseHandle(process);
        }
        if (!config_path.empty()) {
            std::filesystem::remove(config_path);
        }
    }
};

bool wait_ready(rvc::test::Report& report, rvc::worker::SharedBlock& block, HANDLE process) {
    for (int attempt = 0; attempt < 1200; ++attempt) {
        const auto status = block.status();
        if (status == rvc::worker::Status::Ready) {
            return true;
        }
        if (status == rvc::worker::Status::Error) {
            std::printf("[FAIL] worker error: %s\n", block.status_text().c_str());
            report.check("worker_ready", torch::tensor({0.0}), torch::tensor({1.0}), 0.0);
            return false;
        }
        if (WaitForSingleObject(process, 0) == WAIT_OBJECT_0) {
            DWORD exit_code = 0;
            GetExitCodeProcess(process, &exit_code);
            std::printf("[FAIL] worker exited early: %lu\n", exit_code);
            report.check("worker_ready", torch::tensor({0.0}), torch::tensor({1.0}), 0.0);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    report.check("worker_ready", torch::tensor({0.0}), torch::tensor({1.0}), 0.0);
    return false;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;

    const std::string ref_dir = reference_dir();
    std::printf("[worker] 参考数据：%s\n", ref_dir.c_str());
    auto refs = rvc::test::load_refs(ref_dir.c_str());
    const auto input = refs.at("input");
    const auto expected = refs.at("output");
    const auto meta =
        boost::json::parse(read_text_file(ref_dir + "/meta.json")).as_object();
    const int sample_rate = static_cast<int>(meta.at("sample_rate").as_int64());
    const double block_ms = meta.at("block_ms").as_double();
    const double crossfade_ms = meta.at("crossfade_ms").as_double();
    const double extra_ms = meta.at("extra_ms").as_double();
    const uint32_t blocks = static_cast<uint32_t>(meta.at("blocks").as_int64());
    const uint32_t block_frames = static_cast<uint32_t>(meta.at("block_frame").as_int64());
    const auto& ref_params = meta.at("params").as_object();
    rvc::worker::ProcessParams params;
    params.pitch = static_cast<float>(ref_params.at("pitch").to_number<double>());
    params.formant = static_cast<float>(ref_params.at("formant").to_number<double>());
    params.index_rate = static_cast<float>(ref_params.at("index_rate").to_number<double>());
    params.rms_mix = static_cast<float>(ref_params.at("rms_mix").to_number<double>());
    params.threshold = static_cast<float>(ref_params.at("threshold").to_number<double>());
    params.f0_method = static_cast<int32_t>(ref_params.at("f0_method").as_int64());
    const auto* model_dtype = meta.if_contains("model_dtype");
    const bool require_fp16 = model_dtype && model_dtype->as_string() == "float16";
    std::printf("[worker] %u 块 × %u 帧 @ %d Hz，f0_method=%d\n", blocks, block_frames,
                sample_rate, params.f0_method);
    if (input.numel() != static_cast<int64_t>(blocks) * block_frames) {
        std::printf("[FATAL] 参考输入长度 %lld 与 %u 块 x %u 帧不符\n",
                    static_cast<long long>(input.numel()), blocks, block_frames);
        return 2;
    }

    const std::string id = std::to_string(GetCurrentProcessId());
    const std::string map_name = "Local\\RVCCPP_WTEST_" + id + "_map";
    const std::string request_name = "Local\\RVCCPP_WTEST_" + id + "_request";
    const std::string response_name = "Local\\RVCCPP_WTEST_" + id + "_response";

    auto map_result = rvc::worker::SharedBlock::create(map_name);
    auto request_result = rvc::worker::NamedEvent::create(request_name);
    auto response_result = rvc::worker::NamedEvent::create(response_name);
    if (!map_result || !request_result || !response_result) {
        std::printf("[FATAL] 创建 IPC 对象失败\n");
        return 2;
    }
    auto block = std::move(*map_result);
    auto request = std::move(*request_result);
    auto response = std::move(*response_result);
    block.initialize_header();

    const std::string worker_exe = std::filesystem::absolute(worker_executable()).string();
    if (!std::filesystem::exists(worker_exe)) {
        std::printf("[FATAL] 找不到 %s（先构建 rvc_worker）\n", worker_exe.c_str());
        return 2;
    }

    WorkerProcess worker;
    worker.block = &block;
    worker.request = &request;
    worker.response = &response;
    worker.config_path = temp_path(".json");
    const auto* model_path = meta.if_contains("model_path");
    const auto* index_path = meta.if_contains("index_path");
    const std::string index = index_path ? index_path->as_string().c_str() : "";
    {
        std::ofstream config(worker.config_path);
        config << "{\n";
        if (const char* device = std::getenv("RVC_TEST_WORKER_DEVICE"); device && *device)
            config << "  \"device\": " << boost::json::serialize(boost::json::value(device)) << ",\n";
        config
               << "  \"rvc_root\": \"" << json_path(std::filesystem::current_path()) << "\",\n"
               << "  \"model_path\": \""
               << json_path(model_path ? model_path->as_string().c_str() : "assets/weights/f0G48k_infer.pth")
               << "\",\n"
               << "  \"index_path\": \"" << (index.empty() ? "" : json_path(index)) << "\",\n"
               << "  \"sample_rate\": " << sample_rate << ",\n"
               << "  \"block_ms\": " << block_ms << ",\n"
               << "  \"crossfade_ms\": " << crossfade_ms << ",\n"
               << "  \"extra_ms\": " << extra_ms << ",\n"
               << "  \"noise_reference_dir\": \"" << json_path(ref_dir) << "\"\n"
               << "}\n";
    }

    std::string command = quote_arg(worker_exe) + " --map " + quote_arg(map_name) + " --request " +
                          quote_arg(request_name) + " --response " + quote_arg(response_name) +
                          " --config " + quote_arg(worker.config_path);
    std::wstring command_wide(command.begin(), command.end());
    std::vector<wchar_t> command_buffer(command_wide.begin(), command_wide.end());
    command_buffer.push_back(L'\0');

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process_info{};
    const std::wstring working_directory = std::filesystem::current_path().wstring();
    const BOOL launched =
        CreateProcessW(nullptr, command_buffer.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                       working_directory.c_str(), &startup, &process_info);
    if (!launched) {
        std::printf("[FATAL] 启动 worker 失败：%lu\n", GetLastError());
        return 2;
    }
    worker.process = process_info.hProcess;
    CloseHandle(process_info.hThread);
    std::printf("[worker] 已启动 pid=%lu，等待 Ready...\n", process_info.dwProcessId);

    const auto started = std::chrono::steady_clock::now();
    if (!wait_ready(report, block, worker.process)) {
        TerminateProcess(worker.process, 1);
        return report.exit_code();
    }
    const double ready_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
    std::printf("[worker] Ready（启动+加载+prewarm %.0f ms）：%s\n", ready_ms, block.status_text().c_str());
    if (const char* selected = std::getenv("RVC_TEST_WORKER_DEVICE");
        selected && std::string_view(selected).starts_with("dml") &&
        block.status_text().find(std::string(", ") + selected + ",") == std::string::npos) {
        std::printf("[FAIL] worker did not select requested device %s\n", selected);
        TerminateProcess(worker.process, 1);
        return 1;
    }
    if (require_fp16 && block.status_text().find(", FP16,") == std::string::npos) {
        std::printf("[FAIL] 参考使用 CUDA FP16，原生 worker 未启用 FP16\n");
        TerminateProcess(worker.process, 1);
        return 1;
    }

    std::vector<float> outputs;
    outputs.reserve(static_cast<size_t>(blocks) * block_frames);
    double infer_total_ms = 0.0;
    uint32_t sequence = 0;
    for (uint32_t index = 0; index < blocks; ++index) {
        sequence += 1;
        block.set_sequence(sequence);
        block.set_frames(block_frames);
        block.set_params(params);
        const auto* source = input.data_ptr<float>() + static_cast<int64_t>(index) * block_frames;
        std::memcpy(block.input(), source, block_frames * sizeof(float));
        request.set();
        if (!response.wait(30000)) {
            std::printf("[FAIL] block %u 等待超时；worker status=%d \"%s\"\n", index,
                        static_cast<int>(block.status()), block.status_text().c_str());
            TerminateProcess(worker.process, 1);
            return 1;
        }
        if (block.response_sequence() != sequence) {
            // worker 侧处理失败时会把原因写进 status/status_text。
            std::printf("[FAIL] block %u 序列号不匹配；worker status=%d \"%s\"\n", index,
                        static_cast<int>(block.status()), block.status_text().c_str());
            TerminateProcess(worker.process, 1);
            return 1;
        }
        infer_total_ms += block.infer_ms();
        outputs.insert(outputs.end(), block.output(), block.output() + block_frames);
    }
    std::printf("[worker] %u 块完成，worker 内部耗时合计 %.1f ms，平均 %.1f ms/块\n", blocks,
                infer_total_ms, infer_total_ms / static_cast<double>(blocks));

    auto actual = torch::from_blob(outputs.data(), {static_cast<int64_t>(outputs.size())}, torch::kFloat32)
                      .clone();

    // 诊断用（可选）：RVC_WT_DUMP_DIR=<dir> 导出 actual/expected 裸 float32，便于分析
    // worker 端（GPU fp16 / fp32 / CPU）与 Python 参考的相位/对齐差。
    if (const char* dump_dir = std::getenv("RVC_WT_DUMP_DIR"); dump_dir != nullptr && *dump_dir != '\0') {
        std::filesystem::create_directories(dump_dir);
        const auto write_f32 = [&dump_dir](const std::string& name, const torch::Tensor& value) {
            auto cpu = value.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
            std::ofstream stream(std::filesystem::path(dump_dir) / name, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(cpu.data_ptr<float>()),
                         static_cast<std::streamsize>(cpu.numel() * sizeof(float)));
        };
        write_f32("actual.bin", actual);
        write_f32("expected.bin", expected);
        std::printf("[worker] 已导出 actual/expected → %s\n", dump_dir);
    }
    // PM 的周期性合成输入可能在 SOLA 出现近等高峰。CUDA FP16 逐样本对拍使用同精度的真实语音参考。
    report.check("worker_output_vs_python", actual, expected, 5e-2);

    block.set_status(rvc::worker::Status::Stop);
    request.set();
    const DWORD wait = WaitForSingleObject(worker.process, 10000);
    if (wait != WAIT_OBJECT_0) {
        TerminateProcess(worker.process, 2);
        std::printf("[FAIL] worker 未在 Stop 后退出\n");
        return 1;
    }
    DWORD exit_code = 0;
    GetExitCodeProcess(worker.process, &exit_code);
    report.check("worker_exit_code", torch::tensor({static_cast<double>(exit_code)}), torch::tensor({0.0}),
                 0.0);

    std::printf("[worker] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
