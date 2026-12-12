module;
#include "loaded_model.h"
#include <ctranslate2/models/model_reader.h>
#ifdef VOC_CT2_LEGACY_MKL_COMPAT
#include <windows.h>
#endif

module voc.inference.backends.ctranslate2;
import std;

extern "C++" {
namespace voc::ct2_backend {
namespace {
struct ModelReader final : ctranslate2::models::ModelReader {
    explicit ModelReader(std::filesystem::path folder) : folder(std::move(folder)) {}

    std::string get_model_id() const override {
        const auto utf8 = folder.u8string();
        return {utf8.begin(), utf8.end()};
    }

    std::unique_ptr<std::istream> get_file(const std::string& name, bool binary) override {
        auto input = std::make_unique<std::ifstream>(folder / name,
            std::ios::in | (binary ? std::ios::binary : std::ios::openmode{}));
        if (!*input) return nullptr;
        return input;
    }

    std::filesystem::path folder;
};

}

std::shared_ptr<const LoadedModel> load_model(const std::filesystem::path& folder, const std::string& device, const std::string& precision,
                  int device_index) {
#ifdef VOC_CT2_LEGACY_MKL_COMPAT
    // Preserve the prebuilt GPU SDK's default GEMM preference.
    static std::once_flag once;
    std::call_once(once, [] {
        if (GetEnvironmentVariableW(L"CT2_USE_MKL", nullptr, 0) == 0) {
            SetEnvironmentVariableW(L"CT2_USE_MKL", L"1");
        }
    });
#endif
    ctranslate2::models::ModelLoader loader(std::make_shared<ModelReader>(folder));
    loader.device = ctranslate2::str_to_device(device);
    loader.device_indices = {device_index};
    loader.compute_type = ctranslate2::str_to_compute_type(precision);
    return std::make_shared<LoadedModel>(loader.load());
}
}
}
