export module voc.inference.service.funasr;
import std;

export extern "C++" {

namespace voc::vocsp {

bool funasr_assets_available(const std::string& models, const std::string& variant);
std::string transcribe_funasr(const std::string& models, const std::string& variant,
                            const std::vector<float>& mono_16k, std::stop_token stop);

} // namespace voc::vocsp

}
