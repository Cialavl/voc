export module voc.models.uvr.foxjoy.uvr_foxjoy;
import std;

export extern "C++" {

namespace gsv::train {

class FoxJoy {
public:
    FoxJoy(const std::filesystem::path& weights, std::string_view device);
    ~FoxJoy();

    // stereo: interleaved [L,R,L,R...] float32 at 44.1 kHz. Returns the processed
    // stereo signal with the same layout/length. Tensor types stay in the .cpp.
    std::vector<float> reverb(std::span<const float> stereo, std::stop_token stop = {}) const;

private:
    struct Model;
    std::unique_ptr<Model> model_;
};

} // namespace gsv::train

}
