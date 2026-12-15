module voc.compute.gsv.manifest;
import std;
import voc.foundation.text;
import gsv.training.dataset;

extern "C++" {
namespace gsv::train {
std::vector<S1Entry> read_s1_manifest(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 manifest: " + voc::wide_to_utf8(path.wstring()));
    }
    std::vector<S1Entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        if (parts.size() < 3) continue;
        entries.push_back({parts[0], parts[1], parts[2]});
    }
    return entries;
}

FilterResult apply_official_filter(std::int64_t phone_len, std::int64_t semantic_len, const S1DataOptions& options) {
    if (static_cast<double>(semantic_len) > options.max_sec * options.hz) return FilterResult::too_long_semantic;
    if (static_cast<double>(phone_len) > options.max_sec * options.hz / 2.5) return FilterResult::too_long_phoneme;
    const double seconds = static_cast<double>(semantic_len) / options.hz;
    if (seconds <= 0.0) return FilterResult::bad_ratio;
    const double ps_ratio = static_cast<double>(phone_len) / seconds;
    if (ps_ratio > options.max_ps_ratio || ps_ratio < options.min_ps_ratio) return FilterResult::bad_ratio;
    return FilterResult::ok;
}

std::vector<std::int64_t> parse_int_list(std::string_view text) {
    std::vector<std::int64_t> values;
    std::size_t start = 0;
    while (start < text.size()) {
        while (start < text.size() && text[start] == ' ') ++start;
        if (start >= text.size()) break;
        std::size_t end = text.find(' ', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string token(text.substr(start, end - start));
        values.push_back(std::stoll(token));
        start = end;
    }
    return values;
}
} // namespace gsv::train
}
