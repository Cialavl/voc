module;
#include <windows.h>

module gsv.training.publication;
import std;
import gsv.core;
import voc.foundation.paths;
import voc.foundation.text;

extern "C++" {
namespace gsv::train {
namespace {
namespace fs = std::filesystem;

// 业务层只依赖 foundation 的 UTF-8/路径转换，不再 import 模型运行时 gsv.utf8.paths。
fs::path to_path(std::string_view text) { return voc::to_path(text); }
std::string to_utf8(const fs::path& path) { return voc::wide_to_utf8(path.wstring()); }

std::wstring nonce() {
    static std::atomic<unsigned> counter{0};
    return std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(++counter);
}

} // namespace

void validate_experiment_name(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.find_first_of("<>:\"/\\|?*") != name.npos ||
        std::ranges::any_of(name, [](unsigned char c) { return c < 32; }))
        throw std::invalid_argument("实验名称须为有效文件名");
}

void publish_training_file(const fs::path& path, const std::function<void(std::ostream&)>& write) {
    const auto temporary = path.parent_path() / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        write(stream);
        stream.close();
        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(GetLastError(), std::system_category(), "发布训练文件");
        }
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

void publish_checkpoint_alias(const fs::path& saved, const fs::path& alias) {
    const auto temp = alias.parent_path() / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        std::error_code ec;
        fs::create_hard_link(saved,temp,ec);
        if (ec) fs::copy_file(saved,temp);
        if (!MoveFileExW(temp.c_str(),alias.c_str(),MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::system_error(GetLastError(),std::system_category(),"发布最新训练断点");
    } catch (...) {
        std::error_code ec;
        fs::remove(temp,ec);
        throw;
    }
}

fs::path publish_inference_weight(const fs::path& saved, const fs::path& directory,
    std::string_view family, std::string_view version, const std::string& filename) {
    if (version != "v5dev" && version != "v5turbo") throw std::invalid_argument("无效的 V5 权重版本");
    if (filename.find_first_of("<>:\"/\\|?*") != filename.npos)
        throw std::invalid_argument("无效的训练权重文件名");
    const auto dir = directory.empty()
        ? voc::to_path(voc::find_workspace_root()) / "training/gsv" / std::format("{}_weights_{}", family, version)
        : directory;
    fs::create_directories(dir);
    const auto target = dir / to_path(filename);
    if (fs::exists(target) && fs::equivalent(saved,target)) return target;
    const auto temp = dir / (L".gsv-saving-" + nonce() + L".tmp");
    try {
        fs::copy_file(saved,temp);
        if (!MoveFileExW(temp.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::system_error(GetLastError(),std::system_category(),"发布公共推理权重");
    } catch (...) {
        std::error_code ec;
        fs::remove(temp,ec);
        throw;
    }
    return target;
}

void prune_training_checkpoints(const fs::path& keep, std::string_view prefix, std::string_view suffix) {
    for (const auto& entry : fs::directory_iterator(keep.parent_path())) {
        if (entry.path() == keep || !entry.is_regular_file() || entry.is_symlink()) continue;
        const auto name = to_utf8(entry.path().filename());
        if (!name.starts_with(prefix) || !name.ends_with(suffix) || name.size() <= prefix.size() + suffix.size()) continue;
        const auto digits = std::string_view(name).substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        if (!std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) continue;
        std::error_code error;
        fs::remove(entry.path(), error);
        if (error) log::warn("无法清理旧训练检查点：{} ({})", to_utf8(entry.path()), error.value());
    }
}

void prune_lightning_s1_checkpoints(const fs::path& keep) {
    constexpr std::string_view prefix = "epoch=";
    constexpr std::string_view marker = "-step=";
    constexpr std::string_view suffix = ".ckpt";
    const auto digits = [](std::string_view text) {
        return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
    };
    for (const auto& entry : fs::directory_iterator(keep.parent_path())) {
        if (entry.path() == keep || !entry.is_regular_file() || entry.is_symlink()) continue;
        const auto name = to_utf8(entry.path().filename());
        if (!name.starts_with(prefix) || !name.ends_with(suffix)) continue;
        const auto step_position = name.find(marker, prefix.size());
        if (step_position == std::string::npos) continue;
        const auto step_begin = step_position + marker.size();
        if (name.size() <= step_begin + suffix.size()) continue;
        const std::string_view text(name);
        const auto epoch_text = text.substr(prefix.size(), step_position - prefix.size());
        const auto step_text = text.substr(step_begin, name.size() - step_begin - suffix.size());
        if (!digits(epoch_text) || !digits(step_text)) continue;
        std::error_code error;
        fs::remove(entry.path(), error);
        if (error) log::warn("无法清理旧 Lightning 检查点：{} ({})", to_utf8(entry.path()), error.value());
    }
}

}
}
