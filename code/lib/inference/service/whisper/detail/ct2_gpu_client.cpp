#include "lib/inference/service/whisper/detail/ct2_gpu_client.h"
#include "lib/inference/service/detail/runtime_library.h"
#include "lib/inference/service/detail/gpu_abi/inference_gpu.h"
#include "lib/inference/service/whisper/gpu_abi/voc_ct2_api.h"

#include <windows.h>

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <system_error>

namespace voc::whisper::client {
namespace {

constexpr wchar_t legacy_dll[] = L"voc_ct2.dll";
using Library = std::unique_ptr<void, gpu::ReleaseLibrary>;

template<class Function>
Function symbol(const Library& library, const char* name) {
    return reinterpret_cast<Function>(GetProcAddress(static_cast<HMODULE>(library.get()), name));
}

struct Ct2ModuleSession {
    Library library;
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
    const Library module(gpu::open_engine_backend(VOC_INFERENCE_CT2));
    if (module && symbol<VocCt2Open>(module, "voc_ct2_open_v1")) return true;
    return std::filesystem::exists(gpu::installed_module(legacy_dll));
}

ct2::Decoder open_ct2(const std::filesystem::path& folder, const std::string& device, const std::string& precision) {
    // Set the CUDA SDK's GEMM preference before its CRT initializes.
    if (GetEnvironmentVariableW(L"CT2_USE_MKL", nullptr, 0) == 0) {
        _putenv_s("CT2_USE_MKL", "1");
        SetEnvironmentVariableW(L"CT2_USE_MKL", L"1");
    }
    auto session = std::make_shared<Ct2ModuleSession>();
    auto& module = session->library;
    module.reset(gpu::open_engine_backend(VOC_INFERENCE_CT2));
    if (!module) {
        const auto path = gpu::installed_module(legacy_dll);
        module.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
    }
    if (!module) {
        throw std::system_error(GetLastError(), std::system_category(), "加载 CTranslate2 后端或其原生依赖");
    }

    const auto open = symbol<VocCt2Open>(module, "voc_ct2_open_v1");
    session->close = symbol<VocCt2Close>(module, "voc_ct2_close_v1");
    session->decode = symbol<VocCt2Decode>(module, "voc_ct2_decode_v1");
    session->decode_for_routing = symbol<VocCt2Decode>(module, "voc_ct2_decode_for_routing_v1");
    const auto multilingual = symbol<VocCt2IsMultilingual>(module, "voc_ct2_is_multilingual_v1");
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
