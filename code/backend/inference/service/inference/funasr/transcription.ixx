export module voc.inference.service.funasr;
import std;

export extern "C++" {

namespace voc::vocsp {

bool funasr_assets_available(const std::string& models, const std::string& variant);
class FunAsrSession {
public:
    explicit FunAsrSession(std::string_view device);
    bool using_cuda() const noexcept { return cuda_; }
    const std::string& fallback_reason() const noexcept { return reason_; }
    std::string transcribe(const std::string& models, const std::string& variant,
                           const std::vector<float>& mono_16k, std::stop_token stop);
private:
    bool cuda_ = false;
    bool automatic_ = false;
    std::string reason_;
};

} // namespace voc::vocsp

}
