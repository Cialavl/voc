export module voc.inference.service.rvc.utilities;
import std;

export extern "C++" {

namespace voc {
std::optional<int> select_rvc_cuda_device();

struct RvcEncoderStatus {
    std::string format;
    bool available = false;
    std::string detail;
};

std::vector<RvcEncoderStatus> probe_rvc_encoders();
}

}
