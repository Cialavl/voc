module;
#include <torch/types.h>

export module voc.models.uvr.foxjoy.uvr_foxjoy;
import std;

export extern "C++" {

namespace gsv::train {

class FoxJoy {
public:
    FoxJoy(const std::filesystem::path& weights, std::string_view device);
    ~FoxJoy();

    torch::Tensor reverb(const torch::Tensor& stereo, std::stop_token stop) const;

private:
    struct Model;
    std::unique_ptr<Model> model_;
};

} // namespace gsv::train

}
