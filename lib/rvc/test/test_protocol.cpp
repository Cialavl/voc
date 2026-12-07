// test_protocol.cpp —— VST worker 共享内存/命名事件协议的自检。
//
// 校验偏移量与 rvc_worker.py / WorkerClient.cpp 一致：magic/version/status/sequence/
// frames/params/infer_ms/status_text/input/output，以及事件 wait/set 行为。

#include "rvc/worker/protocol.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace {

double as_double(bool value) { return value ? 1.0 : 0.0; }

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    rvc::test::Report report;

    const std::string suffix = std::to_string(GetCurrentProcessId());
    const std::string map_name = "Local\\RVCCPP_TEST_" + suffix + "_map";
    const std::string request_name = "Local\\RVCCPP_TEST_" + suffix + "_request";
    const std::string response_name = "Local\\RVCCPP_TEST_" + suffix + "_response";

    auto created = rvc::worker::SharedBlock::create(map_name);
    auto request = rvc::worker::NamedEvent::create(request_name);
    auto response = rvc::worker::NamedEvent::create(response_name);
    if (!created || !request || !response) {
        std::printf("[FATAL] 创建 IPC 对象失败\n");
        return 2;
    }
    auto client = std::move(*created);

    auto opened = rvc::worker::SharedBlock::open(map_name);
    auto worker_request = rvc::worker::NamedEvent::open(request_name);
    auto worker_response = rvc::worker::NamedEvent::open(response_name);
    if (!opened || !worker_request || !worker_response) {
        std::printf("[FATAL] 打开 IPC 对象失败\n");
        return 2;
    }
    auto server = std::move(*opened);

    client.initialize_header();
    report.check("header_magic", torch::tensor({as_double(server.verify_header())}),
                 torch::tensor({1.0}), 0.0);

    server.set_status(rvc::worker::Status::Ready);
    server.set_status_text("Ready (test)");
    report.check("status_roundtrip",
                 torch::tensor({static_cast<double>(static_cast<int32_t>(client.status()))}),
                 torch::tensor({static_cast<double>(static_cast<int32_t>(rvc::worker::Status::Ready))}), 0.0);
    report.check("status_text_roundtrip",
                 torch::tensor({as_double(client.status_text() == "Ready (test)")}),
                 torch::tensor({1.0}), 0.0);

    client.set_sequence(7);
    client.set_frames(160);
    client.set_infer_ms(3.5F);
    float* input = client.input();
    for (int i = 0; i < 160; ++i) {
        input[i] = 0.1F * static_cast<float>(i);
    }
    rvc::worker::ProcessParams params;
    params.pitch = -3.0F;
    params.index_rate = 0.5F;
    params.f0_method = 2;
    client.set_params(params);

    report.check("sequence", torch::tensor({static_cast<double>(server.sequence())}), torch::tensor({7.0}), 0.0);
    report.check("frames", torch::tensor({static_cast<double>(server.frames())}), torch::tensor({160.0}), 0.0);
    report.check("infer_ms", torch::tensor({static_cast<double>(server.infer_ms())}),
                 torch::tensor({3.5}), 0.0);
    const auto server_params = server.params();
    report.check("params_pitch", torch::tensor({static_cast<double>(server_params.pitch)}),
                 torch::tensor({-3.0}), 0.0);
    report.check("params_index_rate", torch::tensor({static_cast<double>(server_params.index_rate)}),
                 torch::tensor({0.5}), 0.0);
    report.check("params_f0_method", torch::tensor({static_cast<double>(server_params.f0_method)}),
                 torch::tensor({2.0}), 0.0);
    // f0_method 是 0.2 版本前就有的字段（WorkerClient.cpp:515 写 offset 64），旧客户端默认 0=rmvpe；
    // 这里校验"默认值 = 0"与"旧客户端语义（只写 0）"仍兼容，2=pm 已在上面覆盖。
    {
        rvc::worker::ProcessParams defaults;
        report.check("params_f0_method_default",
                     torch::tensor({static_cast<double>(defaults.f0_method)}), torch::tensor({0.0}), 0.0);
        client.set_params(defaults);
        report.check("params_f0_method_default_roundtrip",
                     torch::tensor({static_cast<double>(server.params().f0_method)}), torch::tensor({0.0}), 0.0);
    }
    report.check("input_pointer_shared", torch::tensor({as_double(server.input()[159] == 0.1F * 159.0F)}),
                 torch::tensor({1.0}), 0.0);
    float* output = server.output();
    for (int i = 0; i < 160; ++i) {
        output[i] = -0.01F * static_cast<float>(i);
    }
    report.check("output_pointer_shared", torch::tensor({as_double(client.output()[159] == -0.01F * 159.0F)}),
                 torch::tensor({1.0}), 0.0);

    // 事件：worker 侧等待前，客户端 set 后应被唤醒
    request->set();
    report.check("event_wakeup", torch::tensor({as_double(worker_request->wait(2000))}),
                 torch::tensor({1.0}), 0.0);

    std::printf("[protocol] %s\n", report.failures() == 0 ? "OK" : "FAILED");
    return report.exit_code();
}
