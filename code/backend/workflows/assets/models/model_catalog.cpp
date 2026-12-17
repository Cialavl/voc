// R21：RVC 资源清单与 offline_backend 的加载前检查共用 rvc_offline_rules.h 的同一列表/规则。
// 该头文件为纯规则（无 Torch/模块依赖）；此处用相对包含而非 import，避免 workflows 层新增对
// voc_rvc_service_modules 的链接依赖。
#include "../../../compute/rvc/contracts/rvc_offline_rules.h"

import std;
import voc.workflows.assets.models;

import voc.foundation.paths;
import voc.foundation.text;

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
        // 尺寸必须与 backend/models/torch/longcat/longcat_3.5b 内编的 AOT 静态模型一致（固定 LT=TL=256）；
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

std::vector<ModelFileInfo> gsv_blocks(const std::string& directory) {
    auto encp = file_block_in(directory, "encp.pt", "encp.pt（或完整分片）", true);
    if (!encp.present) {
        const bool split = path_exists(path_join(directory, "encp_s1.pt")) &&
                           path_exists(path_join(directory, "encp_s2.pt")) &&
                           path_exists(path_join(directory, "encp_bridge.pt"));
        if (split) {
            encp.present = true;
            encp.name = "encp（s1 / s2 / bridge）";
        }
    }
    return {
        file_block_in(directory, "ssl.pt", "ssl.pt（HuBERT 语义）", true),
        file_block_in(directory, "bert.pt", "bert.pt（BERT 文本）", true),
        file_block_in(directory, "cfm.pt", "cfm.pt（扩散 CFM）", true),
        file_block_in(directory, "vocoder.pt", "vocoder.pt（声码器）", true),
        file_block_in(directory, "vq.pt", "vq.pt（VQ 语义）", true),
        file_block_in(directory, "refprep.pt", "refprep.pt（参考音处理）", true),
        encp,
        file_block_in(directory, "t2s.pt", "t2s.pt（T2S 声学）", true),
    };
}

std::vector<ModelFileInfo> rvc_blocks(const AppConfig &cfg) {
    // 与 offline_backend.cpp 加载前检查共用 rvc_offline_rules.h：
    //   * HuBERT 组同时列出 pytorch_model.bin 与 config.json（两者都必需）；
    //   * RMVPE 只认固定 assets/rmvpe/rmvpe.pt，不再把目录里任意首个 .pt/.onnx 当音高模型；
    //   * 按所选 f0 算法（cfg.rvc_f0_method）列音高资源；FCPE 必需 assets/fcpe/fcpe.pt，
    //     只有可能走 DirectML（rvc_device=2 自动 / 3 DirectML）时才额外列出可选的 fcpe.onnx。
    // 注：清单不解析 .pth 权重，无法得知模型 if_f0，这里按“带 f0 模型”列出当前算法所需音高资源
    // （非 f0 模型推理时不会检查/加载音高模型；规则函数本身支持 model_has_f0=false）。
    voc::RvcAssetSelection selection;
    selection.model_has_f0 = true;
    selection.f0_method = voc::rvc_f0_method_name(cfg.rvc_f0_method);
    selection.directml = cfg.rvc_device == 2 || cfg.rvc_device == 3;
    std::vector<ModelFileInfo> blocks;
    for (const auto &asset : voc::rvc_required_assets(selection)) {
        const std::string full = cfg.rvc_root.empty()
            ? std::string{} : path_join(cfg.rvc_root, asset.relative_path);
        blocks.push_back(file_block(full, asset.display_name.c_str(), asset.required));
    }
    blocks.push_back(dir_block(cfg.rvc_root.empty() ? std::string{} : path_join(cfg.rvc_root, "assets/weights"),
                               "底模/权重目录 assets/weights", true));
    blocks.push_back(file_block(cfg.rvc_model, "推理权重（.pth）", true));
    return blocks;
}

PathStatus file_state(const std::string& path) {
    if (path.empty()) return {};
    if (!path_exists(path)) return {PathStatus::Missing};
    if (is_directory(path)) return {PathStatus::Directory};
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(to_path(path), ec);
    return ec ? PathStatus{PathStatus::File} : PathStatus{PathStatus::File, bytes};
}
} // namespace
std::string missing_gsv_model(const std::string& directory) {
    if (!is_directory(directory)) return directory.empty() ? "模型目录" : directory;
    for (const auto& file : gsv_blocks(directory))
        if (file.required && !file.present) return file.name;
    return {};
}

ModelCatalog scan_models(const AppConfig &cfg) {
    ModelCatalog result;
    result.longcat = inspect_longcat(cfg);
    result.gsv_blocks = gsv_blocks(cfg.gsv_models);
    result.rvc_blocks = rvc_blocks(cfg);
    result.gsv_reference_exists = path_exists(cfg.gsv_ref_wav);
    result.gsv_ready = is_directory(cfg.gsv_models) && std::ranges::all_of(result.gsv_blocks,
        [](const ModelFileInfo &file) { return !file.required || file.present; });
    // 设置页的“恢复自动”和“恢复默认”共享后台生成的配置，点击时不再遍历目录。
    result.automatic = AppConfig::defaults();
    result.other_gsv_models = AppConfig::auto_gsv_models(1);
    if (cfg.gsv_version != result.automatic.gsv_version)
        std::swap(result.automatic.gsv_models, result.other_gsv_models);
    result.automatic.gsv_version = cfg.gsv_version;
    result.train_graphs = AppConfig::auto_gsv_train_graphs();
    result.funasr = AppConfig::auto_asr_dir("funasr");
    result.denoise = AppConfig::auto_denoise_model(cfg.gsv_root);
    result.denoise_available = path_exists(result.denoise);
    for (const auto &path : {path_join(cfg.models_dir, "text_encoder.pt"),
                             path_join(cfg.models_dir, "vae_decoder.pt"), cfg.gsv_models, cfg.gsv_frontend,
                             cfg.gsv_uvr, result.denoise, cfg.whisper_model, cfg.vad_model, cfg.ctc_model,
                             cfg.ctc_vocab, cfg.gsv_training_base, cfg.rvc_index}) {
        result.path_state.emplace(path, file_state(path));
    }
    return result;
}
} // namespace voc
