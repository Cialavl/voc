// ============================================================================
// src/frontend/en/en_data.hpp —— 英文前端模型数据容器与加载
//
// 二进制格式见 out/models/frontend/README.md §1/§3.7（GSVF 容器）。
// 说明：所有 string_view 都指向 data::FrontendData 内部缓存的文件字节，因此
//      FrontendData 的生命周期必须长于 EnModels（集成时 Frontend 持有 data 即可）。
// ============================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "frontend/data/gsvf.hpp"
#include "frontend/en/en_g2p.hpp"
#include "frontend/en/en_neural.hpp"
#include "frontend/en/en_pos.hpp"
#include "frontend/en/en_wordsegment.hpp"
#include "frontend/frontend_types.hpp"

namespace gsv::frontend::en {

// cmudict.bin / namedict.bin 的读音表（每个词在合并后恰好 1 条读音）
class PronDict {
public:
    std::optional<Error> load(const data::GsvfFile& file);
    bool contains(std::string_view word) const;
    // 取第一个读音追加到 out；词不存在返回 false
    bool first_pron(std::string_view word, std::vector<std::string_view>* out) const;
    std::size_t size() const noexcept { return index_.size(); }

private:
    std::vector<std::string_view> phone_pool_;
    std::span<const std::uint32_t> off_;
    std::span<const std::uint32_t> ids_;
    std::unordered_map<std::string_view, std::uint32_t> index_;
};

struct HomoEntry {
    std::vector<std::string> pron1;
    std::vector<std::string> pron2;
    std::string pos1;
};

// homographs.bin：最终表（含 english.py 对 read/complex 的覆盖）
class HomographTable {
public:
    std::optional<Error> load(const data::GsvfFile& file);
    const HomoEntry* find(std::string_view word) const;

private:
    std::unordered_map<std::string_view, HomoEntry> entries_;
};

// symbols2：符号 -> id（来自生成的 symbols.hpp）
class SymbolTable {
public:
    static const SymbolTable& instance();
    bool contains(std::string_view symbol) const;
    // 不存在返回 -1
    std::int32_t id(std::string_view symbol) const;

private:
    SymbolTable();
    std::unordered_map<std::string_view, std::int32_t> ids_;
};

class EnModels {
public:
    // 从 FrontendData 加载全部 en 数据（缺失/格式错误返回 Error{code="en_data"}）
    std::optional<Error> load(const data::FrontendData& data);

    PronDict cmu;
    PronDict namedict;
    HomographTable homographs;
    PosTagger pos;
    WordSegmenter wordsegment;
    NeuralG2p neural;
    EnglishG2p g2p;
};

// 按 (data_dir, FrontendData 对象) 缓存 EnModels（进程内；同一对象只加载一次）。
// 缓存条目里的 string_view 指向该 FrontendData 持有的文件字节：FrontendData 重建后
// 会通过文件字节地址校验自动失效重载；但**调用期间** FrontendData 必须存活。
// 失败时返回 nullptr 并填充 err。
EnModels* cached_en_models(const data::FrontendData& data, std::optional<Error>* err);

}  // namespace gsv::frontend::en
