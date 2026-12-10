#include "lib/training/synthesis/gsv/common/train/official_data.hpp"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/csrc/jit/serialization/pickle.h>

#include "core/log.hpp"
#include "core/utf8.hpp"
#include "frontend/data/gsvf.hpp"
#include "model/torch_env.hpp"

namespace gsv::train {
namespace {

constexpr std::size_t kSymbolCount = 732;  // text.symbols2.symbols 长度（与官方一致）

std::string trim_cr(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

std::vector<char> read_all_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("无法打开 torch 存档: " + gsv::utf8::to_utf8(path));
    }
    const std::streamoff size = in.tellg();
    if (size < 0) {
        throw std::runtime_error("无法获取 torch 存档大小: " + gsv::utf8::to_utf8(path));
    }
    in.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!in) {
            throw std::runtime_error("读取 torch 存档失败: " + gsv::utf8::to_utf8(path));
        }
    }
    return bytes;
}

// Python torch.save 的单张量归档：顶层 IValue 可能直接是 Tensor，也可能是 {"0": tensor}
torch::Tensor ivalue_to_tensor(const c10::IValue& root, const std::filesystem::path& path) {
    if (root.isTensor()) return root.toTensor().to(torch::kCPU);
    if (root.isGenericDict()) {
        const auto& dict = root.toGenericDict();
        const auto it = dict.find(c10::IValue(std::string("0")));
        if (it != dict.end() && it->value().isTensor()) {
            return it->value().toTensor().to(torch::kCPU);
        }
    }
    if (root.isTuple()) {
        for (const c10::IValue& element : root.toTuple()->elements()) {
            if (element.isTensor()) return element.toTensor().to(torch::kCPU);
        }
    }
    throw std::runtime_error("torch 存档顶层不是张量: " + gsv::utf8::to_utf8(path));
}

}  // namespace

void warn_dataset_contents(const std::filesystem::path& experiment) {
    const auto warn = [&](const char* entry, const char* message) {
        gsv::log::warn("{}：{}", message, gsv::utf8::to_utf8(experiment / entry));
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
        throw std::runtime_error("无法读取 2-name2text.txt: " + gsv::utf8::to_utf8(path));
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
        throw std::runtime_error("无法读取 6-name2semantic.tsv: " + gsv::utf8::to_utf8(path));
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

torch::Tensor load_tensor_utf8(const std::filesystem::path& path) {
    // 重要：不能走 torch::load(InputArchive)：libtorch 的 InputArchive::load_from 只认
    // C++ OutputArchive / TorchScript 归档（zip 里必须有 constants.pkl），读 Python
    // torch.save 的产物会报 "PytorchStreamReader failed locating file constants.pkl"。
    // 正确入口是 torch::jit::pickle_load(bytes)（与 src/model/pt_archive.cpp 同款结论）。
    const std::vector<char> bytes = read_all_bytes(path);
    const c10::IValue root = torch::jit::pickle_load(bytes);
    return ivalue_to_tensor(root, path);
}

std::optional<torch::Tensor> try_load_tensor_utf8(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return std::nullopt;
    return load_tensor_utf8(path);
}

void save_tensor_utf8(const torch::Tensor& tensor, const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("无法写入 torch 存档: " + gsv::utf8::to_utf8(path));
    }
    torch::save(tensor, out);
}

void save_tensor_list_utf8(const std::vector<torch::Tensor>& tensors, const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("无法写入 torch 存档: " + gsv::utf8::to_utf8(path));
    }
    torch::save(tensors, out);
}

std::vector<torch::Tensor> load_tensor_list_utf8(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法打开 torch 存档: " + gsv::utf8::to_utf8(path));
    }
    std::vector<torch::Tensor> tensors;
    torch::load(tensors, in);
    return tensors;
}

std::uintmax_t file_size_quiet(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size;
}

namespace {

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char ch : text) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

const char* dtype_name(const torch::Tensor& tensor) {
    switch (tensor.scalar_type()) {
        case torch::kFloat32: return "float32";
        case torch::kFloat16: return "float16";
        case torch::kInt64: return "int64";
        case torch::kInt32: return "int32";
        default: return nullptr;
    }
}

}  // namespace

int export_tensor_list_raw(const RawExportOptions& options) {
    std::vector<torch::Tensor> tensors;
    try {
        gsv::model::initialize();
        tensors = load_tensor_list_utf8(options.features);
    } catch (const std::exception& error) {
        gsv::log::error("读取张量列表失败: {}", error.what());
        return 1;
    }
    if (tensors.empty()) {
        gsv::log::error("张量列表为空: {}", gsv::utf8::to_utf8(options.features));
        return 1;
    }
    try {
        std::filesystem::create_directories(options.out_dir);
    } catch (const std::exception& error) {
        gsv::log::error("创建输出目录失败: {}", error.what());
        return 1;
    }
    const std::filesystem::path bin_path = options.out_dir / "tensors.bin";
    const std::filesystem::path json_path = options.out_dir / "tensors.json";
    std::ofstream bin(bin_path, std::ios::binary | std::ios::trunc);
    if (!bin) {
        gsv::log::error("无法写入 {}", gsv::utf8::to_utf8(bin_path));
        return 1;
    }
    std::ostringstream json;
    json << "{\n";
    json << "  \"format\": \"gsv_cpp.raw_tensor_list/1\",\n";
    json << "  \"source\": \"" << json_escape(gsv::utf8::to_utf8(options.features)) << "\",\n";
    json << "  \"count\": " << tensors.size() << ",\n";
    json << "  \"tensors\": [\n";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const torch::Tensor tensor = tensors[i].detach().to(torch::kCPU).contiguous();
        const char* dtype = dtype_name(tensor);
        if (dtype == nullptr) {
            gsv::log::error("张量 {} 的 dtype 不支持 raw 导出: {}", i, static_cast<int>(tensor.scalar_type()));
            return 1;
        }
        const std::uint64_t bytes = static_cast<std::uint64_t>(tensor.numel()) *
                                    static_cast<std::uint64_t>(tensor.element_size());
        bin.write(reinterpret_cast<const char*>(tensor.data_ptr()), static_cast<std::streamsize>(bytes));
        json << "    {\"name\": \"tensor_" << i << "\", \"dtype\": \"" << dtype << "\", \"shape\": [";
        for (std::int64_t d = 0; d < tensor.dim(); ++d) {
            if (d > 0) json << ", ";
            json << tensor.size(d);
        }
        json << "], \"offset\": " << offset << ", \"bytes\": " << bytes << "}";
        if (i + 1 < tensors.size()) json << ",";
        json << "\n";
        offset += bytes;
    }
    json << "  ],\n";
    json << "  \"total_bytes\": " << offset << "\n";
    json << "}\n";
    bin.flush();
    if (!bin) {
        gsv::log::error("写入 {} 失败", gsv::utf8::to_utf8(bin_path));
        return 1;
    }
    {
        std::ofstream meta(json_path, std::ios::binary | std::ios::trunc);
        if (!meta) {
            gsv::log::error("无法写入 {}", gsv::utf8::to_utf8(json_path));
            return 1;
        }
        meta << json.str();
    }
    gsv::log::plain("== raw 导出：{} 个张量，{:.2f} MB ==", tensors.size(),
                    static_cast<double>(offset) / 1048576.0);
    gsv::log::info("tensors.bin -> {}", gsv::utf8::to_utf8(bin_path));
    gsv::log::info("tensors.json -> {}", gsv::utf8::to_utf8(json_path));
    return 0;
}

}  // namespace gsv::train
