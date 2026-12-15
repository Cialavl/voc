module voc.compute.gsv.manifest;
import std;
import voc.foundation.text;
import gsv.training.dataset;

extern "C++" {
namespace gsv::train {
std::vector<S2Entry> read_s2_manifest(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 manifest: " + voc::wide_to_utf8(path.wstring()));
    }
    std::vector<S2Entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        if (parts.size() < 5) continue;
        entries.push_back({parts[0], parts[1], parts[2], parts[3], parts[4]});
    }
    return entries;
}

// 官方 V4 loader 的时长过滤：size_bytes / sampling_rate / 2（TextAudioSpeakerLoaderV4:580-593）
double wav_file_duration(const std::filesystem::path& path, double sample_rate) {
    const std::uintmax_t bytes = file_size_quiet(path);
    return static_cast<double>(bytes) / sample_rate / 2.0;
}
} // namespace gsv::train
}
