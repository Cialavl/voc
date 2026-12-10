// ============================================================================
// src/frontend/zh/erhua.hpp —— chinese2._merge_erhua 的 C++ 移植（儿化）
//
// 数据：out/models/frontend/zh/erhua.bin（must 8 词 / not 44 词，README §3.3）
// 逻辑逐行照抄 GPT_SoVITS/text/chinese2.py:142-177：
//   1) 词末“儿”读 er1 -> er2；
//   2) 非 must_erhua 且（not_erhua 或 pos in {a,j,nr}）直接返回；
//   3) len(finals) != len(word) 直接返回；
//   4) 词末“儿”读 er2/er5 且 word[-2:] 不在 not_erhua 时，韵母改为 "er"+前字韵母声调。
// ============================================================================
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/frontend_types.hpp"
#include "frontend/zh/zh_internal.hpp"

namespace gsv::frontend::zh {

class Erhua {
public:
    Erhua() = default;

    static std::optional<Error> load(const std::filesystem::path& data_dir, Erhua* out);

    // 就地修改 finals（initials 逻辑上不变，但返回也不变；保留引用参数是为了对齐 Python 签名）。
    std::optional<Error> merge_erhua(const std::vector<std::string>& initials,
                                     std::vector<std::string>* finals,
                                     std::string_view word, std::string_view pos) const;

    bool ready() const noexcept { return ready_; }

private:
    std::unordered_set<std::string> must_;
    std::unordered_set<std::string> not_;
    bool ready_ = false;
};

}  // namespace gsv::frontend::zh
