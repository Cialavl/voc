module;

#include <windows.h>

#include <cstdlib>

module voc.inference.service.whisper.detail;
import std;
import voc.inference.service.runtime.gpu_abi;
import voc.inference.service.runtime;
import voc.inference.service.whisper.gpu_abi;

extern "C++" {
namespace voc::whisper::client {
namespace {

struct Ct2ModuleSession {
    gpu::RuntimeLibrary library;
    void* model = nullptr;
    VocCt2Close close = nullptr;
    VocCt2Decode decode = nullptr;
    VocCt2Decode decode_for_routing = nullptr;

    ~Ct2ModuleSession() {
        if (model) close(model);
    }
};

} // namespace

bool ct2_module_available() {
    const auto module = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_CT2);
    return module.symbol<VocCt2Open>("voc_ct2_open_v1") != nullptr;
}

ct2::Decoder open_ct2(const std::filesystem::path& folder, const std::string& device, const std::string& precision) {
    // Set the CUDA SDK's GEMM preference before its CRT initializes.
    if (GetEnvironmentVariableW(L"CT2_USE_MKL", nullptr, 0) == 0) {
        _putenv_s("CT2_USE_MKL", "1");
        SetEnvironmentVariableW(L"CT2_USE_MKL", L"1");
    }
    auto session = std::make_shared<Ct2ModuleSession>();
    auto& module = session->library;
    module = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_CT2);
    if (!module) throw std::runtime_error("CTranslate2 GPU 服务不可用：" + voc::inference::describe(gpu::last_load_diagnostic()));

    const auto open = module.symbol<VocCt2Open>("voc_ct2_open_v1");
    session->close = module.symbol<VocCt2Close>("voc_ct2_close_v1");
    session->decode = module.symbol<VocCt2Decode>("voc_ct2_decode_v1");
    session->decode_for_routing = module.symbol<VocCt2Decode>("voc_ct2_decode_for_routing_v1");
    const auto multilingual = module.symbol<VocCt2IsMultilingual>("voc_ct2_is_multilingual_v1");
    if (!open || !session->close || !session->decode) throw std::runtime_error("CTranslate2 模块接口版本不匹配");

    VocCt2ModelInfo info{};
    char error[1024]{};
    session->model = open(folder.c_str(), device.c_str(), precision.c_str(), &info, error, sizeof(error));
    if (!session->model) throw std::runtime_error(std::string("CTranslate2 加载失败：") + error);
    return {
        .mel_bins = info.mel_bins,
        .device = info.device,
        .precision = info.precision,
        .multilingual = !multilingual || multilingual(session->model),
        .can_defer = session->decode_for_routing != nullptr,
        .forward = [session = std::move(session)](std::span<const float> mel, const std::string& language, bool defer) {
            auto text = std::make_unique<std::array<char, ct2::decode_text_capacity>>();
            char actual_language[16]{};
            char error[1024]{};
            const auto decode = defer ? session->decode_for_routing : session->decode;
            if (!decode(session->model, mel.data(), language.c_str(), actual_language, sizeof(actual_language),
                        text->data(), text->size(), error, sizeof(error))) {
                throw std::runtime_error(error);
            }
            return ct2::Decoded{text->data(), actual_language};
        },
    };
}

} // namespace voc::whisper::client
} // extern "C++"
