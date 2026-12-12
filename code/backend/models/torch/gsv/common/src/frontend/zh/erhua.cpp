module;
// ============================================================================
// src/frontend/zh/erhua.cpp
// ============================================================================

module gsv.frontend;
import std;
import gsv.frontend.zh;

extern "C++" {
namespace gsv::frontend::zh {
namespace {

bool is_a_j_nr(std::string_view pos) { return pos == "a" || pos == "j" || pos == "nr"; }

}  // namespace

std::optional<Error> Erhua::load(const std::filesystem::path& data_dir, Erhua* out) {
    out->ready_ = false;
    data::GsvfFile file;
    if (auto err = data::GsvfFile::open(data_dir / "zh" / "erhua.bin", &file)) {
        return err;
    }
    if (file.kind() != 6) {
        return make_error("zh_erhua_data", "zh/erhua.bin kind != 6");
    }
    for (const std::string_view item : file.string_pool("must")) {
        out->must_.emplace(item);
    }
    for (const std::string_view item : file.string_pool("not")) {
        out->not_.emplace(item);
    }
    if (out->must_.empty() || out->not_.empty()) {
        return make_error("zh_erhua_data", "zh/erhua.bin pools empty");
    }
    out->ready_ = true;
    return std::nullopt;
}

std::optional<Error> Erhua::merge_erhua(const std::vector<std::string>& initials,
                                        std::vector<std::string>* finals, std::string_view word,
                                        std::string_view pos) const {
    if (!ready_) {
        return make_error("zh_erhua", "Erhua not loaded");
    }
    (void)initials;  // Python 里 initials 不变；保留参数与签名一致
    const std::vector<char32_t> word_cps = to_cps(word);
    const std::size_t n = word_cps.size();
    // 1) fix er1
    for (std::size_t i = 0; i < finals->size(); ++i) {
        if (i + 1 == finals->size() && i < n && word_cps[i] == U'\u513F' && (*finals)[i] == "er1") {
            (*finals)[i] = "er2";
        }
    }
    const bool must = must_.find(std::string(word)) != must_.end();
    const bool is_not = not_.find(std::string(word)) != not_.end();
    // 2) 发音
    if (!must && (is_not || is_a_j_nr(pos))) {
        return std::nullopt;
    }
    // 3) "……" 等情况直接返回
    if (finals->size() != n) {
        return std::nullopt;
    }
    // 4) 与前一个字发同音
    std::vector<std::string> new_initials;
    std::vector<std::string> new_finals;
    new_initials.reserve(finals->size());
    new_finals.reserve(finals->size());
    const std::string last2 = word_cps.size() >= 2
                                  ? cps_to_string(word_cps.data() + (word_cps.size() - 2), 2)
                                  : std::string(word);
    const bool last2_not_erhua = not_.find(last2) != not_.end();
    for (std::size_t i = 0; i < finals->size(); ++i) {
        std::string phn = (*finals)[i];
        if (i + 1 == finals->size() && i < n && word_cps[i] == U'\u513F' &&
            (phn == "er2" || phn == "er5") && !last2_not_erhua && !new_finals.empty() &&
            !new_finals.back().empty()) {
            phn = std::string("er") + new_finals.back().back();
        }
        new_initials.push_back(i < initials.size() ? initials[i] : std::string());
        new_finals.push_back(std::move(phn));
    }
    *finals = std::move(new_finals);
    return std::nullopt;
}

}  // namespace gsv::frontend::zh
} // extern "C++"
