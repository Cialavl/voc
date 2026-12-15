module voc.inference.service.rvc.utilities;
import std;
import rvc.engine;
import rvc.io.probe;

extern "C++" {
namespace voc {
std::optional<int> select_rvc_cuda_device() { return rvc::core::select_cuda_inference_device(); }

std::vector<RvcEncoderStatus> probe_rvc_encoders() {
    const auto native = rvc::io::probe_media_foundation_encoders();
    std::vector<RvcEncoderStatus> result;
    result.reserve(native.size());
    for (const auto& item : native) result.push_back({item.format, item.available, item.detail});
    return result;
}
}
}
