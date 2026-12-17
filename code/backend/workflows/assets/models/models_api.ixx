export module voc.workflows.assets.models;
import std;
export import voc.workflows.settings.config;
export import voc.assets.download;

export extern "C++" {

namespace voc::vocsp {
// GSV_MODEL_HUB may point to an HF-compatible mirror with the same immutable revisions.
bool fetch_g2pw_onnx(const std::filesystem::path& file, std::string_view hub = {});
bool prepare_g2pw_frontend(const std::filesystem::path& frontend, std::stop_token stop);
void install_gsv_models(const std::filesystem::path& workspace, std::string_view group, std::string_view hub);
bool fetch_hub_weight(const std::filesystem::path& file, std::string_view hub, std::string_view relative_url,
                      std::uint64_t size, std::string_view sha256);
}

namespace voc::assets {

struct WeightCandidate {
    std::string path;
    std::string label;
};

std::string pretrained_s2_path(const AppConfig& config, int version);
std::vector<WeightCandidate> collect_weight_candidates(const AppConfig& config, int type);

} // namespace voc::assets

namespace voc {
struct ModelFileInfo {
    std::string name;        // 文件名
    bool required = true;    // 是否必需
    bool present = false;    // 是否存在
    std::uint64_t bytes = 0; // 文件大小（不存在为 0）
};

// 模型目录扫描结果：文件清单 + dit 包尺寸 + 问题列表
struct ModelStatus {
    bool dir_exists = false;
    std::string dir;
    std::string package; // dit_lt*_pkg 目录名（可能为空）
    int lt = 0;
    int tl = 0;
    bool package_ok = false; // 包尺寸与内编静态模型一致（LT=TL=256）
    std::vector<ModelFileInfo> files;
    std::vector<std::string> issues; // 缺文件 / 包尺寸不符等，可直接展示
    bool ready = false;              // 必需文件与模型包都就位
};

struct PathStatus {
    enum Kind { Unset, Missing, Directory, File };
    Kind kind = Unset;
    std::optional<std::uintmax_t> bytes;
};

struct ModelCatalog {
    ModelStatus longcat;
    std::vector<ModelFileInfo> gsv_blocks, rvc_blocks;
    AppConfig automatic;
    std::string other_gsv_models;
    const std::string& default_gsv_models(int version) const {
        return version == automatic.gsv_version ? automatic.gsv_models : other_gsv_models;
    }
    std::map<std::string, PathStatus> path_state;
    std::string denoise, funasr, train_graphs;
    bool denoise_available = false;
    bool gsv_ready = false;
    bool gsv_reference_exists = false;
};

std::string missing_gsv_model(const std::string& directory);
ModelCatalog scan_models(const AppConfig &config);
} // namespace voc

}
