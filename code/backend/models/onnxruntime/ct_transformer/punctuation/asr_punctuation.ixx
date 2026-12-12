export module voc.models.ct_transformer.punctuation.asr_punctuation;
import std;

export extern "C++" {

namespace voc::vocsp {

class AsrPunctuation {
public:
    explicit AsrPunctuation(const std::filesystem::path& model, std::string_view device = "auto");
    bool using_directml() const noexcept;
    ~AsrPunctuation();

    std::string restore(const std::string& text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp

}
