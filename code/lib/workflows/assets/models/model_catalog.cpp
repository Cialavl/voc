#include "lib/workflows/assets/models/model_catalog.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <fstream>
#include <filesystem>

namespace voc {
namespace {
ModelStatus inspect_longcat(const AppConfig &cfg) {
    ModelStatus st;
    st.dir = cfg.models_dir;
    st.dir_exists = is_directory(st.dir);

    // 文件清单：4 个必需项 + 另一个 VAE 编码器（非当前编码器仅展示，required=false）。
    // 顺序固定（text encoder → 两个 VAE 编码器 → VAE 解码器 → sentencepiece），设置页按行展示。
    auto add_file = [&st](const char *name, bool required) {
        ModelFileInfo info;
        info.name = name;
        info.required = required;
        if (!st.dir.empty()) {
            const std::string full = path_join(st.dir, name);
            info.present = path_exists(full);
            if (info.present) {
                // 中文路径必须经 to_path 转宽字符，否则 file_size 会按 ANSI 解读
                std::error_code ec;
                const auto bytes = std::filesystem::file_size(to_path(full), ec);
                info.bytes = ec ? 0 : static_cast<std::uint64_t>(bytes);
            }
        }
        st.files.push_back(std::move(info));
    };
    add_file("text_encoder.pt", true);
    add_file("vae_encoder.pt", cfg.encoder == 0);
    add_file("vae_encoder_mean.pt", cfg.encoder == 1);
    add_file("vae_decoder.pt", true);
    add_file("umt5_spiece.model", true);

    if (!st.dir_exists) {
        st.issues.push_back("模型目录不存在：" + st.dir);
        st.ready = false;
        return st;
    }

    for (const ModelFileInfo &info : st.files) {
        if (info.required && !info.present)
            st.issues.push_back("缺少文件：" + info.name);
    }

    // DiT 是 AOTInductor 包：找 dit_lt*_pkg 目录并读 shape.txt 的 LT/TL
    for (const auto &e : list_directory(st.dir)) {
        if (!e.directory)
            continue;
        if (e.name.rfind("dit_lt", 0) != 0 || e.name.find("_pkg") == std::string::npos)
            continue;
        st.package = e.name;
        std::ifstream shape(to_path(path_join(e.path, "shape.txt")));
        std::int64_t lt = 0, tl = 0;
        if (shape >> lt >> tl) {
            st.lt = static_cast<int>(lt);
            st.tl = static_cast<int>(tl);
        }
        break;
    }
    if (st.package.empty()) {
        st.issues.push_back("没找到 dit_lt*_pkg 模型包");
    } else {
        // 尺寸必须与 lib/tvlib 内编的 AOT 静态模型一致（固定 LT=TL=256）；
        // 不符说明模型包是别的导出尺寸，需按 aoti_static/README.md 重新生成源码并重编。
        st.package_ok = st.lt == 256 && st.tl == 256;
        if (!st.package_ok) {
            st.issues.push_back("模型包尺寸不符：" + st.package + " · LT=" + std::to_string(st.lt) +
                                " TL=" + std::to_string(st.tl) + "（内编静态模型要求 LT=256 TL=256）");
        }
    }

    const bool required_ok = std::all_of(st.files.begin(), st.files.end(), [](const ModelFileInfo &info) {
        return !info.required || info.present;
    });
    st.ready = st.dir_exists && required_ok && st.package_ok;
    return st;
}

std::string first_file_in(const std::string &dir, std::string_view extension) {
    for (const DirEntry &entry : list_directory(dir)) {
        if (entry.directory)
            continue;
        if (path_extension(entry.name) != extension)
            continue;
        return entry.path;
    }
    return {};
}

std::string first_subdir_in(const std::string &dir, std::string_view prefix, std::string_view suffix) {
    for (const DirEntry &entry : list_directory(dir)) {
        if (!entry.directory)
            continue;
        if (!prefix.empty() && entry.name.rfind(prefix, 0) != 0)
            continue;
        if (!suffix.empty()) {
            if (entry.name.size() < suffix.size())
                continue;
            if (entry.name.compare(entry.name.size() - suffix.size(), suffix.size(), suffix) != 0)
                continue;
        }
        return entry.path;
    }
    return {};
}

ModelFileInfo file_block_in(const std::string &dir, const char *name, const char *display_name, bool required) {
    ModelFileInfo info;
    info.name = display_name != nullptr ? display_name : name;
    info.required = required;
    const std::string path = path_join(dir, name);
    info.present = path_exists(path);
    info.bytes = info.present ? file_size(path) : 0;
    return info;
}

ModelFileInfo file_block(const std::string &path, const char *display_name, bool required) {
    ModelFileInfo info;
    info.name = display_name;
    info.required = required;
    info.present = !path.empty() && path_exists(path);
    info.bytes = info.present ? file_size(path) : 0;
    return info;
}

ModelFileInfo dir_block(const std::string &dir, const char *display_name, bool required) {
    ModelFileInfo info;
    info.name = display_name;
    info.required = required;
    info.present = !dir.empty() && is_directory(dir);
    return info;
}

std::vector<ModelFileInfo> longcat_blocks(const AppConfig &cfg) {
    return {
        file_block_in(cfg.models_dir, "text_encoder.pt", "text_encoder.pt", true),
        file_block_in(cfg.models_dir, "vae_encoder.pt", "vae_encoder.pt", true),
        file_block_in(cfg.models_dir, "vae_decoder.pt", "vae_decoder.pt", true),
        dir_block(first_subdir_in(cfg.models_dir, "dit_", "_pkg"), "DiT 模型包（dit_*_pkg）", true),
        file_block_in(cfg.models_dir, "umt5_spiece.model", "umt5_spiece.model", true),
    };
}

std::vector<ModelFileInfo> gsv_blocks(const AppConfig &cfg) {
    return {
        file_block_in(cfg.gsv_models, "ssl.pt", "ssl.pt（HuBERT 语义）", true),
        file_block_in(cfg.gsv_models, "bert.pt", "bert.pt（BERT 文本）", true),
        file_block_in(cfg.gsv_models, "cfm.pt", "cfm.pt（扩散 CFM）", true),
        file_block_in(cfg.gsv_models, "vocoder.pt", "vocoder.pt（声码器）", true),
        file_block_in(cfg.gsv_models, "vq.pt", "vq.pt（VQ 语义）", true),
        file_block_in(cfg.gsv_models, "t2s.pt", "t2s.pt（T2S 声学）", true),
    };
}

std::vector<ModelFileInfo> rvc_blocks(const AppConfig &cfg) {
    const std::string assets = cfg.rvc_root.empty() ? std::string{} : path_join(cfg.rvc_root, "assets");
    std::string rmvpe = first_file_in(path_join(assets, "rmvpe"), ".pt");
    if (rmvpe.empty())
        rmvpe = first_file_in(path_join(assets, "rmvpe"), ".onnx");
    return {
        file_block_in(path_join(assets, "hubert_base"), "pytorch_model.bin", "hubert_base/pytorch_model.bin",
                      true),
        file_block(rmvpe, "rmvpe 音高模型", true),
        dir_block(path_join(assets, "weights"), "底模/权重目录 assets/weights", true),
        file_block(cfg.rvc_model, "推理权重（.pth）", true),
    };
}

bool gsv_model_files_ready(const std::string &dir) {
    if (!is_directory(dir))
        return false;
    for (const char *name : {"ssl.pt", "bert.pt", "vq.pt", "refprep.pt", "t2s.pt", "cfm.pt", "vocoder.pt"}) {
        if (!path_exists(path_join(dir, name)))
            return false;
    }
    const bool split_encp = path_exists(path_join(dir, "encp_s1.pt")) &&
                            path_exists(path_join(dir, "encp_s2.pt")) &&
                            path_exists(path_join(dir, "encp_bridge.pt"));
    return split_encp || path_exists(path_join(dir, "encp.pt"));
}

std::string file_state(const std::string &path) {
    if (path.empty())
        return std::string("未设置");
    if (!path_exists(path))
        return std::string("缺失");
    if (is_directory(path))
        return std::string("目录存在");
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(to_path(path), ec);
    return ec ? std::string("存在") : (std::string("就绪 · ") + format_bytes(bytes));
}
} // namespace
ModelCatalog scan_models(const AppConfig &cfg) {
    ModelCatalog result;
    result.longcat = inspect_longcat(cfg);
    result.longcat_blocks = longcat_blocks(cfg);
    result.gsv_blocks = gsv_blocks(cfg);
    result.rvc_blocks = rvc_blocks(cfg);
    result.gsv_ready = gsv_model_files_ready(cfg.gsv_models);
    result.automatic.models_dir = AppConfig::auto_models_dir();
    result.automatic.gsv_models = AppConfig::auto_gsv_models(cfg.gsv_version);
    result.automatic.gsv_frontend = AppConfig::auto_gsv_frontend();
    result.automatic.gsv_uvr = AppConfig::auto_gsv_uvr();
    result.automatic.gsv_training_base = AppConfig::auto_gsv_training_base();
    result.automatic.rvc_root = AppConfig::auto_rvc_root();
    result.automatic.rvc_model = AppConfig::auto_rvc_model();
    result.automatic.rvc_index = AppConfig::auto_rvc_index();
    std::string denoise_weight;
    {
        std::vector<std::string> candidates;
        candidates.push_back(
            path_join(path_join(path_join(exe_directory(), "models"), "gsv"), "denoise/pytorch_model.bin"));
        candidates.push_back(path_join(path_join(path_join(path_join(exe_directory(), ".."), "models"), "gsv"),
                                       "denoise/pytorch_model.bin"));
        candidates.push_back(
            path_join(path_join(path_join(cfg.gsv_root, "out/models"), "denoise"), "pytorch_model.bin"));
        candidates.push_back(
            path_join(path_join(path_join(path_parent(cfg.gsv_root), "GPT-SoVITS/tools/denoise-model"),
                                "speech_frcrn_ans_cirm_16k"),
                      "pytorch_model.bin"));
        for (const std::string &candidate : candidates) {
            if (path_exists(candidate)) {
                denoise_weight = candidate;
                break;
            }
        }
        if (denoise_weight.empty())
            denoise_weight = candidates.front();
    }
    result.denoise = std::move(denoise_weight);
    for (const auto &path : {path_join(cfg.models_dir, "text_encoder.pt"),
                             path_join(cfg.models_dir, "vae_decoder.pt"), cfg.gsv_models, cfg.gsv_frontend,
                             cfg.gsv_uvr, result.denoise, cfg.whisper_model, cfg.vad_model, cfg.ctc_model}) {
        result.path_state.emplace(path, file_state(path));
    }
    return result;
}
} // namespace voc
