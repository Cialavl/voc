module voc.compute.gsv.manifest;
import std;
import gsv.core;
import gsv.frontend.data;
import voc.foundation.text;

extern "C++" {
namespace gsv::train {
namespace {
constexpr std::size_t kSymbolCount = 732;  // text.symbols2.symbols 长度（与官方一致）

std::string trim_cr(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

std::string to_utf8(const std::filesystem::path& path) { return voc::wide_to_utf8(path.wstring()); }

} // namespace

void warn_dataset_contents(const std::filesystem::path& experiment) {
    const auto warn = [&](const char* entry, const char* message) {
        gsv::log::warn("{}：{}", message, to_utf8(experiment / entry));
    };
    for (const auto* name : {"3-bert","4-cnhubert","5-wav32k"}) {
        std::error_code ec;
        const auto dir = experiment / name;
        if (!std::filesystem::is_directory(dir, ec)) {
            warn(name,"数据集目录不存在");
        } else if (std::string_view(name) != "3-bert" && std::filesystem::is_empty(dir,ec)) {
            warn(name,std::string_view(name) == "4-cnhubert" ? "缺少Hubert数据集" : "缺少音频数据集");
        }
    }
    std::ifstream phones(experiment / "2-name2text.txt",std::ios::binary);
    if (phones.peek() == std::ifstream::traits_type::eof()) warn("2-name2text.txt","缺少音素数据集");
    std::ifstream semantic(experiment / "6-name2semantic.tsv");
    std::string line;
    std::getline(semantic,line);  // header
    while (std::getline(semantic,line)) if (line.find_first_not_of(" \r\t") != line.npos) return;
    warn("6-name2semantic.tsv","缺少语义数据集");
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            parts.push_back(line.substr(start));
            break;
        }
        parts.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    return parts;
}

std::vector<Name2TextEntry> read_name2text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 2-name2text.txt: " + to_utf8(path));
    }
    std::vector<Name2TextEntry> entries;
    std::string line;
    while (std::getline(in, line)) {
        line = trim_cr(std::move(line));
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        // 官方 data_utils.py::TextAudioSpeakerLoaderV4 只收 len(tmp) == 4 的行
        if (parts.size() != 4) continue;
        entries.push_back({parts[0], parts[1], parts[2], parts[3]});
    }
    return entries;
}

std::vector<Name2SemanticEntry> read_name2semantic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 6-name2semantic.tsv: " + to_utf8(path));
    }
    std::vector<Name2SemanticEntry> entries;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        line = trim_cr(std::move(line));
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        if (parts.size() < 2) continue;
        // 官方最终文件带表头（webui.py:1006 用 "item_name\tsemantic_audio"）
        if (first && parts[0] == "item_name") {
            first = false;
            continue;
        }
        first = false;
        entries.push_back({parts[0], parts[1]});
    }
    return entries;
}

std::optional<SymbolTable> SymbolTable::load(const std::filesystem::path& symbols_bin, std::string* error) {
    gsv::frontend::data::GsvfFile file;
    if (auto err = gsv::frontend::data::GsvfFile::open(symbols_bin, &file)) {
        if (error != nullptr) *error = "打开 symbols.bin 失败: " + err->message;
        return std::nullopt;
    }
    if (file.kind() != 1) {  // 与 zh_g2p.cpp 一致：symbols.bin kind == 1
        if (error != nullptr) *error = "symbols.bin kind != 1";
        return std::nullopt;
    }
    const std::vector<std::string_view> symbols = file.string_pool("symbols");
    if (symbols.size() != kSymbolCount) {
        if (error != nullptr) {
            *error = "symbols.bin 符号数 " + std::to_string(symbols.size()) + " != " + std::to_string(kSymbolCount);
        }
        return std::nullopt;
    }
    SymbolTable table;
    table.symbol_to_id_.reserve(symbols.size());
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        table.symbol_to_id_.emplace(std::string(symbols[i]), static_cast<std::int64_t>(i));
    }
    const auto unk = table.symbol_to_id_.find("UNK");
    if (unk == table.symbol_to_id_.end()) {
        if (error != nullptr) *error = "symbols.bin 缺少 UNK";
        return std::nullopt;
    }
    table.unk_id_ = unk->second;
    return table;
}

bool SymbolTable::map_phones(std::string_view phones_text, std::vector<std::int64_t>* ids,
                             std::string* error) const {
    ids->clear();
    std::size_t start = 0;
    while (start <= phones_text.size()) {
        std::size_t space = phones_text.find(' ', start);
        if (space == std::string_view::npos) space = phones_text.size();
        const std::string symbol(phones_text.substr(start, space - start));
        if (!symbol.empty()) {
            const auto it = symbol_to_id_.find(symbol);
            if (it == symbol_to_id_.end()) {
                if (error != nullptr) *error = "音素符号不在 symbols2 表内: \"" + symbol + "\"";
                ids->clear();
                return false;
            }
            ids->push_back(it->second);
        }
        if (space == phones_text.size()) break;
        start = space + 1;
    }
    return true;
}

std::uintmax_t file_size_quiet(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size;
}
} // namespace gsv::train
}
