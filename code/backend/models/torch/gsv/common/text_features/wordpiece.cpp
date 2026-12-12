module;
#include <boost/json.hpp>

module gsv.text_features;
import std;
import gsv.frontend.utf8;

extern "C++" {
namespace gsv::model {
namespace fs = std::filesystem;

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
}
