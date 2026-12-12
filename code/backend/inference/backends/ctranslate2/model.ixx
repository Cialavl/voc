module;
#include <ctranslate2/models/model.h>

export module voc.inference.backends.ctranslate2;
import std;

export namespace voc::ct2_backend {
using Models = std::vector<std::shared_ptr<const ctranslate2::models::Model>>;
Models load_model(const std::filesystem::path& folder, const std::string& device, const std::string& precision,
                  int device_index = 0);
}
