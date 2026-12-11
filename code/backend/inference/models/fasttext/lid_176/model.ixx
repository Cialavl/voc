export module voc.models.fasttext.lid_176;
import std;

export namespace voc::models::fasttext {
class Lid176 {
public:
    explicit Lid176(const std::filesystem::path& model_path);
    ~Lid176();
    std::vector<std::string> predict(std::string_view line, int count, float threshold) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
