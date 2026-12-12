export module voc.compute.gsv.audio;
import std;

export namespace voc::compute {
std::vector<float> decode_mono(const std::filesystem::path& path, int rate);
std::vector<float> resample_mono(std::span<const float> samples, int source_rate, int rate);
void encode_annotation(const std::filesystem::path& source, const std::filesystem::path& draft, std::string_view extension);
}
