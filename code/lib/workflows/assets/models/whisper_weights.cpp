#include "lib/workflows/assets/models/whisper_weights.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "lib/workflows/assets/models/asr_download.h"

#include <algorithm>
#include <stdexcept>

import voc.inference.whisper;

namespace voc::vocsp {
namespace {

struct Preset {
    std::string_view name;
    const wchar_t* repo;
    std::uint64_t config_bytes;
    std::string_view config_sha;
    bool json_vocabulary;
    std::uint64_t vocabulary_bytes;
    std::string_view vocabulary_sha;
    std::uint64_t weight_bytes;
    std::string_view weight_sha;
};

constexpr std::string_view kVocabularyMultilingual = "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913";
constexpr std::string_view kVocabularyLargeV3 = "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1";

constexpr Preset presets[] = {
    {"medium", L"Systran/faster-whisper-medium", 2257,
     "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807", false, 459861, kVocabularyMultilingual, 1527906378,
     "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"},
    {"medium.en", L"Systran/faster-whisper-medium.en", 2643,
     "4a1848ebabe7938d9797c15a2e8e4ce1d36e6fd4a43d096ae5955257c67c7962", false, 422309,
     "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf", 1527904330,
     "11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b"},
    {"large-v2", L"Systran/faster-whisper-large-v2", 2796,
     "d86b7a7664a12559d644aa210a32ce9a7e03913e794b7ea4fb7182de69e273a7", false, 459861, kVocabularyMultilingual, 3086912962,
     "bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a"},
    {"large-v3", L"Systran/faster-whisper-large-v3", 2394,
     "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9", true, 1068114, kVocabularyLargeV3, 3087284237,
     "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"},
    {"large-v3-turbo", L"dropbox-dash/faster-whisper-large-v3-turbo", 2263,
     "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e", true, 1068114, kVocabularyLargeV3, 1617884929,
     "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"},
};

const Preset& by_name(std::string_view name) {
    const auto found = std::ranges::find(presets, name, &Preset::name);
    if (found == std::end(presets)) throw std::invalid_argument("未知 Faster-Whisper 模型预设");
    return *found;
}

} // namespace

std::string ct2_preset_path(const std::string& preset) {
    by_name(preset);
    return path_join(path_join(find_workspace_root(), "downloaded_models/whisper/ct2"), preset);
}

bool prepare_ct2_preset(const std::string& name, const std::string& folder, std::stop_token stop) {
    const auto& preset = by_name(name);
    if (!ct2_backend_available()) {
        throw std::runtime_error("推理模块未提供 Faster-Whisper 所需的 CTranslate2 后端");
    }
    const auto root = to_path(folder);
    const auto base = std::wstring(L"https://huggingface.co/") + preset.repo + L"/resolve/main/";
    const auto fetch = [&](const wchar_t* name, std::uint64_t bytes, std::string_view sha) {
        if (stop.stop_requested()) return false;
        const auto url = base + name;
        try {
            return ensure_asr_asset(root, {name, url.c_str(), bytes, sha}, stop, true);
        } catch (const std::runtime_error&) {
            if (stop.stop_requested()) return false;
            const auto mirror = std::wstring(L"https://modelscope.cn/api/v1/models/XXXXRT/faster-whisper/repo?Revision=master&FilePath=faster-whisper-") +
                utf8_to_wide(preset.name) + L"/" + name;
            return ensure_asr_asset(root, {name, mirror.c_str(), bytes, sha}, stop, true);
        }
    };
    return fetch(L"config.json", preset.config_bytes, preset.config_sha) &&
        fetch(preset.json_vocabulary ? L"vocabulary.json" : L"vocabulary.txt", preset.vocabulary_bytes, preset.vocabulary_sha) &&
        fetch(L"model.bin", preset.weight_bytes, preset.weight_sha);
}

} // namespace voc::vocsp
