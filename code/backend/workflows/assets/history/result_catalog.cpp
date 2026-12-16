module voc.workflows.assets.history.result_catalog;
import std;
import voc.foundation.paths;
import voc.foundation.file_identity;
import voc.foundation.text;

namespace voc::workflows::assets {

bool is_audio_output_extension(std::string_view ext) {
    static constexpr std::string_view kExtensions[] = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".wma"};
    for (const auto item : kExtensions)
        if (ext == item)
            return true;
    return false;
}

std::string audio_format_label(std::string_view path) {
    std::string ext = path_extension(std::string(path));
    if (!ext.empty() && ext.front() == '.')
        ext.erase(0, 1);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return ext;
}

std::vector<ResultItem> scan_results(const std::string& directory, std::stop_token stop, const AudioProbe& probe) {
    std::vector<ResultItem> results;
    const auto scan = [&](const std::string& dir, const char* module) {
        if (!is_directory(dir))
            return;
        for (const auto& e : list_directory(dir)) {
            if (stop.stop_requested())
                return;
            if (e.directory)
                continue;
            const std::string ext = path_extension(e.name);
            if (!is_audio_output_extension(ext))
                continue;
            ResultItem r;
            r.path = e.path;
            r.name = e.name;
            r.module = module;
            r.format = audio_format_label(e.path);
            r.bytes = e.size;
            r.write_time = e.write_time;
            if (ext == ".wav" && probe) {
                AudioProbeInfo info;
                if (probe(e.path, info)) {
                    r.seconds = info.seconds;
                    r.sample_rate = info.sample_rate;
                    r.channels = info.channels;
                }
            }
            results.push_back(std::move(r));
        }
    };
    // 模块子目录（新布局）：output\longcat、output\gsv、output\rvc
    scan(path_join(directory, "longcat"), "longcat");
    scan(path_join(directory, "gsv"), "gsv");
    scan(path_join(directory, "rvc"), "rvc");
    // 旧布局：输出根目录的历史文件按龙猫克隆归档
    scan(directory, "longcat");
    std::sort(results.begin(), results.end(),
              [](const ResultItem& a, const ResultItem& b) { return a.write_time > b.write_time; });
    return results;
}

std::string result_identity(std::string_view path) {
    if (path.empty()) return {};
    auto native = to_path(path);
    std::error_code error;
    auto full = std::filesystem::weakly_canonical(native, error);
    if (error || full.empty()) full = std::filesystem::absolute(native, error).lexically_normal();
    return path_case_key(full.generic_wstring());
}

void refresh_registered_results(std::vector<ResultItem>& items, std::stop_token stop, const AudioProbe& probe) {
    std::erase_if(items, [&](ResultItem& item) {
        if (stop.stop_requested()) return false;
        const auto identity = file_identity(item.path);
        if (!identity.bytes && !identity.modified) return true;
        constexpr std::uint64_t epoch = 116'444'736'000'000'000ULL;
        item.bytes = identity.bytes;
        item.write_time = identity.modified > epoch
            ? static_cast<std::int64_t>((identity.modified - epoch) / 10'000'000ULL) : 0;
        AudioProbeInfo info;
        if (probe && path_extension(item.path) == ".wav" && !probe(item.path, info)) info = {};
        item.sample_rate = info.sample_rate;
        item.channels = info.channels;
        item.seconds = info.seconds;
        return false;
    });
}

void merge_result_items(std::vector<ResultItem>& target, const std::vector<ResultItem>& extra) {
    std::set<std::string> seen;
    std::vector<ResultItem> merged;
    merged.reserve(target.size() + extra.size());
    for (auto& item : target) {
        if (seen.insert(result_identity(item.path)).second) merged.push_back(std::move(item));
    }
    for (const auto& item : extra) {
        if (seen.insert(result_identity(item.path)).second) merged.push_back(item);
    }
    // 与 scan_results 的既有口径一致：write_time 降序；stable_sort 保留同批内的登记顺序。
    std::ranges::stable_sort(merged, [](const ResultItem& a, const ResultItem& b) {
        return a.write_time > b.write_time;
    });
    target = std::move(merged);
}

bool contains_result_path(std::span<const ResultItem> items, std::string_view path) {
    const auto identity = result_identity(path);
    if (identity.empty()) return false;
    return std::ranges::any_of(items, [&](const ResultItem& item) {
        return result_identity(item.path) == identity;
    });
}

} // namespace voc::workflows::assets
