module;
#include <fasttext.h>

module voc.models.fasttext.lid_176;
import std;

namespace voc::models::fasttext {
namespace {
class FastTextPredictor : public ::fasttext::FastText {
public:
    void load_file(const std::filesystem::path& model_path) {
        std::ifstream model(model_path, std::ios::binary | std::ios::ate);
        if (!model || model.tellg() < 8) throw std::runtime_error("Cannot open fastText language model");
        model.seekg(0);
        if (!checkModel(model)) throw std::runtime_error("Invalid fastText language model");
        loadModel(model);
        if (!model) throw std::runtime_error("Incomplete fastText language model");
    }
};

}

struct Lid176::Impl {
    FastTextPredictor predictor;
};

Lid176::Lid176(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
    impl_->predictor.load_file(path);
}

Lid176::~Lid176() = default;

std::vector<std::string> Lid176::predict(std::string_view input, int count, float threshold) const {
    std::istringstream line{std::string(input)};
    std::vector<std::pair<::fasttext::real, std::string>> predictions;
    impl_->predictor.predictLine(line, predictions, count, threshold);
    std::vector<std::string> labels;
    labels.reserve(predictions.size());
    for (auto& [score, label] : predictions) {
        if (label.starts_with("__label__")) label.erase(0, 9);
        labels.push_back(std::move(label));
    }
    return labels;
}

}
