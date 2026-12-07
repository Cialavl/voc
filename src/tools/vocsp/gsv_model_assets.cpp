#include "tools/vocsp/gsv_model_assets.h"
#include "tools/vocsp/asr_ct2.h"
#include "tools/vocsp/asr_funasr.h"
#include "tools/vocsp/asr_punctuation.h"
#include "tools/vocsp/asr_uniasr.h"
#include "core/text.h"
#include <print>
#include <stdexcept>

namespace voc::vocsp {
namespace {
struct Asset {
    std::string_view group, path, url;
    std::uint64_t bytes;
    std::string_view sha256;
};
constexpr Asset assets[] = {
#include "tools/vocsp/gsv_model_catalog.inc"
};
}
void install_gsv_models(const std::filesystem::path& workspace,std::string_view group,std::string_view hub) {
    if (group!="all" && group!="base" && group!="uvr" && group!="g2pw" && group!="asr")
        throw std::invalid_argument("模型分组须为 all、base、uvr、g2pw 或 asr");
    for (const auto& asset : assets) {
        if (group!="all" && group!=asset.group) continue;
        const auto target=workspace/std::filesystem::u8path(asset.path);
        const bool transferred=fetch_hub_weight(target,hub,asset.url,asset.bytes,asset.sha256);
        std::println("{} {}",transferred?"downloaded":"verified",asset.path);
    }
    if (group=="all" || group=="g2pw") {
        constexpr auto relative="gsv_cpp/out/models/frontend/g2pw/g2pW.onnx";
        std::println("{} {}",fetch_g2pw_onnx(workspace/relative,hub)?"downloaded":"verified",relative);
    }
    if (group=="all" || group=="asr") {
        const auto root=workspace/"downloaded_models";
        for (const auto* preset : {"medium","medium.en","large-v2","large-v3","large-v3-turbo"}) {
            const auto target=wide_to_utf8((root/"whisper"/"ct2"/preset).wstring());
            if (!prepare_ct2_preset(preset,target,{})) throw std::runtime_error("Whisper 模型准备中止");
            std::println("ready Whisper {}",preset);
        }
        const auto funasr=root/"funasr";
        for (const auto* variant : {"nano","paraformer"}) {
            if (!prepare_funasr_assets(wide_to_utf8(funasr.wstring()),variant,{},true))
                throw std::runtime_error("FunASR 模型准备中止");
            std::println("ready {}",variant);
        }
        if (!AsrPunctuation::prepare(funasr/"punc",{}) || !UniAsr::prepare(funasr/"uniasr-yue",{}))
            throw std::runtime_error("标点或粤语模型准备中止");
        std::println("ready punctuation and Cantonese UniASR");
    }
}
}
