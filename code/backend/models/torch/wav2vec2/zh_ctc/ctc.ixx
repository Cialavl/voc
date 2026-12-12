export module voc.models.wav2vec2.ctc;
import std;

export namespace voc::ctc {
struct Scores {
    std::shared_ptr<const float> data;
    int frames = 0;
    int vocab = 0;
    explicit operator bool() const { return data && frames > 0 && vocab > 0; }
};

// The result owns contiguous CPU storage. Input spans are borrowed only for the call.
class Model {
public:
    Model(const std::string& path, bool cuda);
    ~Model();
    Scores forward(std::span<const float> samples) const;
private:
    struct State;
    std::unique_ptr<State> state_;
};
Scores copy_logits(std::span<const float> data, int frames, int vocab);
Scores log_probabilities(const Scores& logits);
}
