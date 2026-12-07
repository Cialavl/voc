#pragma once
#include "model/script_module.hpp"
#include <unordered_map>

namespace gsv::model {
class EncoderWeights {
public:
    explicit EncoderWeights(const std::filesystem::path& source);
    void apply(ScriptModule& graph, std::string_view prefix, bool* changed = nullptr) const;
private:
    std::unordered_map<std::string, torch::Tensor> tensors_;
};

class EncoderVocabulary {
public:
    explicit EncoderVocabulary(const std::filesystem::path& directory);
    std::vector<std::int64_t> ids(std::string_view normalized_text) const;
private:
    std::unordered_map<std::string,std::int64_t> tokens_;
    bool lowercase_ = true;
};
}
