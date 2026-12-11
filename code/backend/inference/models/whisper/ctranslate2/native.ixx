export module voc.models.whisper.ctranslate2.native;
import std;
export import voc.models.whisper.ctranslate2;

export extern "C++" {

namespace voc::whisper::ct2 {

Decoder open_native(const std::filesystem::path& folder, const std::string& device, const std::string& precision);

} // namespace voc::whisper::ct2

}
