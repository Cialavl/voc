module;
#include <torch/types.h>
#include <windows.h>
#include <objbase.h>

module rvc.io;
import std;
import voc.audio.ffmpeg;

extern "C++" {
namespace rvc::io {
void write_pymss_m4a(const std::filesystem::path& path, const torch::Tensor& interleaved,
                     int sample_rate, int kbps, const M4aOptions& options) {
    if (interleaved.dim() != 2 || interleaved.size(0) == 0 || interleaved.size(1) < 1 || interleaved.size(1) > 2)
        throw std::invalid_argument("Expected mono or stereo audio for M4A");
    auto pcm = interleaved.to(at::kCPU, at::kFloat).contiguous();
    GUID id{};
    wchar_t guid[39]{};
    if (FAILED(CoCreateGuid(&id)) || !StringFromGUID2(id, guid, 39)) throw std::runtime_error("Create M4A temporary name");
    const auto temporary = std::filesystem::absolute(path).parent_path() / (std::wstring(guid) + L".tmp");
    struct Cleanup {
        const std::filesystem::path& file;
        ~Cleanup() { std::error_code ignored; std::filesystem::remove(file, ignored); }
    } cleanup{temporary};
    voc::audio::encode_m4a(temporary, {pcm.data_ptr<float>(), static_cast<std::size_t>(pcm.numel())},
                           static_cast<int>(pcm.size(1)), sample_rate, kbps, options.codec, options.aac_at_quality);
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::system_error(GetLastError(), std::system_category(), "Publish M4A audio");
}
}
}
