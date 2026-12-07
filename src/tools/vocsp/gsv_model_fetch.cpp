#include "tools/vocsp/gsv_model_assets.h"
#include "tools/vocsp/asr_download.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace voc::vocsp {
bool fetch_hub_weight(const std::filesystem::path& file,std::string_view hub,std::string_view relative_url,
                      std::uint64_t size,std::string_view sha256) {
    if (hub.empty()) {
        if (const char* configured=std::getenv("GSV_MODEL_HUB"); configured && *configured) hub=configured;
        else hub="https://huggingface.co";
    }
    while (hub.ends_with('/')) hub.remove_suffix(1);
    if (!hub.starts_with("https://") && !hub.starts_with("http://"))
        throw std::invalid_argument("模型镜像须为 HTTP 或 HTTPS 地址");
    const auto url=std::string(hub)+"/"+std::string(relative_url);
    return download_model_file(file,std::filesystem::u8path(url).wstring(),size,sha256,false);
}

bool fetch_g2pw_onnx(const std::filesystem::path& file,std::string_view hub) {
    return fetch_hub_weight(file,hub,"Artrajz/G2PWModel-v2-onnx/resolve/301484da9cf5dd58d5e0ec3e92234f8b1e52fc31/g2pW.onnx",
        635212732,"2eb3c71fd95117b2e1abef8d2d0cd78aae894bbe7f0fac105ddc9c32ce63cbd0");
}
}
