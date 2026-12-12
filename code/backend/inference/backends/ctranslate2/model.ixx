export module voc.inference.backends.ctranslate2;
import std;

export extern "C++" {
namespace voc::ct2_backend {
struct LoadedModel;
std::shared_ptr<const LoadedModel> load_model(const std::filesystem::path& folder, const std::string& device,
                                             const std::string& precision, int device_index = 0);
}
}
