#include "lib/workflows/assets/models/gsv_model_assets.h"
#include "lib/workflows/assets/models/asr_download.h"
#include "lib/foundation/text/text.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace voc::vocsp {
namespace {
constexpr std::string_view g2pw_url =
    "Artrajz/G2PWModel-v2-onnx/resolve/301484da9cf5dd58d5e0ec3e92234f8b1e52fc31/g2pW.onnx";
constexpr std::uint64_t g2pw_bytes = 635212732;
constexpr std::string_view g2pw_sha256 = "2eb3c71fd95117b2e1abef8d2d0cd78aae894bbe7f0fac105ddc9c32ce63cbd0";

std::wstring model_url(std::string_view hub, std::string_view relative_url) {
    if (hub.empty()) {
        if (const char* configured=std::getenv("GSV_MODEL_HUB"); configured && *configured) hub=configured;
        else hub="https://huggingface.co";
    }
    while (hub.ends_with('/')) hub.remove_suffix(1);
    if (!hub.starts_with("https://") && !hub.starts_with("http://"))
        throw std::invalid_argument("模型镜像须为 HTTP 或 HTTPS 地址");
    return voc::utf8_to_wide(std::string(hub) + "/" + std::string(relative_url));
}
} // namespace

bool fetch_hub_weight(const std::filesystem::path& file, std::string_view hub, std::string_view relative_url,
    std::uint64_t size, std::string_view sha256) {
    return download_model_file(file, model_url(hub, relative_url), size, sha256, false);
}

bool fetch_g2pw_onnx(const std::filesystem::path& file,std::string_view hub) {
    return fetch_hub_weight(file, hub, g2pw_url, g2pw_bytes, g2pw_sha256);
}

bool prepare_g2pw_frontend(const std::filesystem::path& frontend, std::stop_token stop) {
    const auto mode = std::getenv("GSV_G2PW");
    if (stop.stop_requested()) return false;
    if (frontend.empty() || (mode && std::string_view(mode) == "off")) return true;
    const auto data = frontend / "g2pw";
    if (!std::filesystem::is_regular_file(data / "chars.bin") ||
        !std::filesystem::is_regular_file(data / "bert_chars.bin")) return true;
    const auto url = model_url({}, g2pw_url);
    return ensure_asr_asset(data, {L"g2pW.onnx", url.c_str(), g2pw_bytes, g2pw_sha256}, stop);
}
}
