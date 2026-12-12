module voc.compute.rvc;
import std;

extern "C++" {
namespace rvc::train {
std::filesystem::path train_checkpoint_path(const std::filesystem::path& dir,
                                            const std::string& prefix,
                                            std::int64_t global_step,
                                            bool if_latest) {
    const std::string name = if_latest
                                 ? std::format("{}_2333333.pth", prefix)
                                 : std::format("{}_{}.pth", prefix, global_step);
    return dir / name;
}

std::expected<std::optional<std::filesystem::path>, std::string> find_latest_train_checkpoint(
    const std::filesystem::path& dir, const std::string& prefix) {
    std::error_code error;
    if (!std::filesystem::is_directory(dir, error)) {
        return std::optional<std::filesystem::path>{};
    }
    std::optional<std::filesystem::path> latest;
    std::int64_t latest_number = -1;
    const std::string expected_prefix = prefix + "_";
    for (const auto& entry : std::filesystem::directory_iterator(dir, error)) {
        if (error) {
            return std::unexpected("遍历检查点目录失败：" + error.message());
        }
        if (!entry.is_regular_file(error) || error) {
            error.clear();
            continue;
        }
        const auto utf8_name = entry.path().filename().u8string();
        const std::string name(utf8_name.begin(), utf8_name.end());
        if (name.size() <= expected_prefix.size() + 4) {
            continue;
        }
        if (name.compare(0, expected_prefix.size(), expected_prefix) != 0) {
            continue;
        }
        if (name.substr(name.size() - 4) != ".pth") {
            continue;
        }
        const std::string digits = name.substr(expected_prefix.size(),
                                               name.size() - expected_prefix.size() - 4);
        if (digits.empty() ||
            !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            continue;
        }
        std::int64_t number = 0;
        try {
            number = std::stoll(digits);
        } catch (const std::exception&) {
            continue;
        }
        if (number > latest_number) {
            latest_number = number;
            latest = entry.path();
        }
    }
    return latest;
}

} // namespace rvc::train
}
