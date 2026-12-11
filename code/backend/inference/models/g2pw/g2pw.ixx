export module voc.models.g2pw;
import std;
import gsv.frontend.frontend_types;

export extern "C++" {
namespace gsv::frontend::zh {

class G2PWOnnx {
public:
    G2PWOnnx();
    ~G2PWOnnx();
    G2PWOnnx(G2PWOnnx&&) noexcept;
    G2PWOnnx& operator=(G2PWOnnx&&) noexcept;
    G2PWOnnx(const G2PWOnnx&) = delete;
    G2PWOnnx& operator=(const G2PWOnnx&) = delete;

    // data_dir = out/models/frontend。失败（数据缺失 / ORT 不可用 / 模型加载失败）返回 Error，
    // 调用方据此回退到词典模式；不抛异常。
    static std::optional<Error> load(const std::filesystem::path& data_dir,
                                     std::unique_ptr<G2PWOnnx>* out);

    bool ready() const noexcept;

    // window_text：纯中文窗口文本（码点）；query_positions：每个查询字在 window_text 中的码点下标。
    // 返回与 query_positions 等长的 TONE3 拼音（失败/不支持的字符返回空串，调用方保留原 pypinyin 结果）。
    std::optional<Error> predict(std::string_view window_text,
                                 const std::vector<std::int32_t>& query_positions,
                                 std::vector<std::string>* out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gsv::frontend::zh
}
