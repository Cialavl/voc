#include "model/encoder_source.hpp"
#include "core/utf8.hpp"
#include "frontend/utf8.hpp"
#include "rvc/io/checkpoint.hpp"
#include <boost/json.hpp>
#include <fstream>

namespace gsv::model {
namespace fs = std::filesystem;

EncoderWeights::EncoderWeights(const fs::path& source) {
    if (source.empty()) return;
    const auto path = fs::is_directory(source) ? source / "pytorch_model.bin" : source;
    auto loaded = rvc::io::load_checkpoint_value(path);
    if (!loaded) throw std::runtime_error("加载编码器权重失败: " + loaded.error());
    if (!loaded->is_dict()) throw std::runtime_error("编码器权重需要张量字典");
    for (const auto& [key,value] : loaded->as_dict()) {
        if (key.is_string() && value.is_tensor()) tensors_.emplace(key.as_string(),value.as_tensor());
    }
    if (tensors_.empty()) throw std::runtime_error("编码器权重没有张量: " + utf8::to_utf8(path));
}

void EncoderWeights::apply(ScriptModule& graph, std::string_view prefix, bool* changed) const {
    if (tensors_.empty()) return;
    const torch::NoGradGuard guard;
    const auto copy = [&](std::string_view name, const torch::Tensor& dest, bool buffer) {
        if (!name.starts_with(prefix)) throw std::runtime_error("编码器图的参数名称不匹配: " + std::string(name));
        std::string key(name.substr(prefix.size()));
        auto it = tensors_.find(key);
        if (it == tensors_.end()) {
            constexpr std::string_view gain = ".parametrizations.weight.original0", vector = ".parametrizations.weight.original1";
            if (key.ends_with(gain)) key.replace(key.size()-gain.size(),gain.size(),".weight_g");
            else if (key.ends_with(vector)) key.replace(key.size()-vector.size(),vector.size(),".weight_v");
            it = tensors_.find(key);
        }
        if (it == tensors_.end()) {
            if (buffer && (key.ends_with("position_ids") || key.ends_with("token_type_ids"))) return;
            throw std::runtime_error("编码器权重缺少 " + key);
        }
        if (!it->second.sizes().equals(dest.sizes())) throw std::runtime_error("编码器参数形状不匹配: " + key);
        if (changed && !*changed && !at::equal(dest, it->second)) *changed = true;
        dest.copy_(it->second);
    };
    for (const auto& p : graph.module().named_parameters()) copy(p.name,p.value,false);
    for (const auto& b : graph.module().named_buffers()) copy(b.name,b.value,true);
}

EncoderVocabulary::EncoderVocabulary(const fs::path& source) {
    const auto dir = fs::is_directory(source) ? source : source.parent_path();
    std::ifstream input(dir/"tokenizer.json",std::ios::binary);
    if (input) {
        const std::string data((std::istreambuf_iterator<char>(input)),{});
        auto doc = boost::json::parse(data);
        const auto& model = doc.at("model").as_object();
        if (model.at("type").as_string() != "WordPiece")
            throw std::runtime_error("V5 中文 BERT 需要 WordPiece 词表");
        for (const auto& word : model.at("vocab").as_object()) tokens_.emplace(std::string(word.key()),word.value().as_int64());
        if (const auto* normalizer = doc.as_object().if_contains("normalizer"); normalizer && normalizer->is_object()) {
            if (const auto* flag = normalizer->as_object().if_contains("lowercase")) lowercase_ = flag->as_bool();
        }
    } else {
        std::ifstream vocab(dir/"vocab.txt",std::ios::binary);
        if (!vocab) throw std::runtime_error("中文 BERT 目录缺少 tokenizer.json 或 vocab.txt");
        std::string word;
        for (std::int64_t id=0; std::getline(vocab,word); ++id) {
            if (!word.empty() && word.back()=='\r') word.pop_back();
            tokens_.emplace(word,id);
        }
    }
    for (const auto* name : {"[CLS]","[SEP]","[UNK]"}) {
        if (!tokens_.contains(name)) throw std::runtime_error(std::string("BERT 词表缺少 ")+name);
    }
}

std::vector<std::int64_t> EncoderVocabulary::ids(std::string_view text) const {
    std::vector<std::int64_t> result{tokens_.at("[CLS]")};
    const auto unknown = tokens_.at("[UNK]");
    for (auto cp : utf8::to_codepoints(text)) {
        if (lowercase_ && cp >= U'A' && cp <= U'Z') cp += U'a'-U'A';
        const auto found = tokens_.find(utf8::encode(cp));
        result.push_back(found == tokens_.end() ? unknown : found->second);
    }
    result.push_back(tokens_.at("[SEP]"));
    return result;
}
}
