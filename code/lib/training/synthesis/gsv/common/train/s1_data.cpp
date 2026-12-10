#include "lib/training/synthesis/gsv/common/train/s1_data.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/log.hpp"
#include "core/paths.hpp"
#include "core/time.hpp"
#include "core/utf8.hpp"
#include "frontend/frontend.hpp"
#include "model/compare.hpp"
#include "model/script_module.hpp"
#include "model/torch_env.hpp"
#include "pipeline/infer_support.hpp"
#include "lib/training/synthesis/gsv/common/train/official_data.hpp"

namespace gsv::train {
namespace {

struct Entry {
    std::string name;
    std::string text;
    std::string wav16k;
};

std::vector<Entry> read_manifest(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("无法读取 manifest: " + gsv::utf8::to_utf8(path));
    }
    std::vector<Entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::vector<std::string> parts = split_tabs(line);
        if (parts.size() < 3) continue;
        entries.push_back({parts[0], parts[1], parts[2]});
    }
    return entries;
}

torch::Tensor codes_to_1d(const torch::Tensor& codes) {
    torch::Tensor result = codes.to(torch::kLong).contiguous();
    if (result.dim() == 1) return result;
    if (result.dim() == 2 && result.size(0) == 1) return result[0];
    if (result.dim() == 3 && result.size(0) == 1 && result.size(1) == 1) return result[0][0];
    throw std::runtime_error("语义 token 形状不支持: " + gsv::model::shape_string(result));
}

struct Sample {
    torch::Tensor phones;    // int64 [Lx]
    torch::Tensor bert;      // fp32 [1024, Lx]
    torch::Tensor semantic;  // int64 [Ly]
    std::string name;
};

constexpr std::int64_t kBertDim = 1024;

// 官方 AR/data/dataset.py::Text2SemanticDataset.init_batch 的过滤（140-199）
enum class FilterResult { ok, too_long_semantic, too_long_phoneme, bad_ratio };

FilterResult apply_official_filter(std::int64_t phone_len, std::int64_t semantic_len, const S1DataOptions& options) {
    if (static_cast<double>(semantic_len) > options.max_sec * options.hz) return FilterResult::too_long_semantic;
    if (static_cast<double>(phone_len) > options.max_sec * options.hz / 2.5) return FilterResult::too_long_phoneme;
    const double seconds = static_cast<double>(semantic_len) / options.hz;
    if (seconds <= 0.0) return FilterResult::bad_ratio;
    const double ps_ratio = static_cast<double>(phone_len) / seconds;
    if (ps_ratio > options.max_ps_ratio || ps_ratio < options.min_ps_ratio) return FilterResult::bad_ratio;
    return FilterResult::ok;
}

std::vector<std::int64_t> parse_int_list(std::string_view text) {
    std::vector<std::int64_t> values;
    std::size_t start = 0;
    while (start < text.size()) {
        while (start < text.size() && text[start] == ' ') ++start;
        if (start >= text.size()) break;
        std::size_t end = text.find(' ', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string token(text.substr(start, end - start));
        values.push_back(std::stoll(token));
        start = end;
    }
    return values;
}

// 官方 <100 条复制：dataset.py:179-188（factor = max(2, int(min_num / leng))）
std::vector<Sample> duplicate_if_small(std::vector<Sample> samples) {
    constexpr std::size_t kMinNum = 100;
    if (samples.empty() || samples.size() >= kMinNum) return samples;
    const std::size_t factor = std::max<std::size_t>(2, kMinNum / samples.size());
    std::vector<Sample> expanded;
    expanded.reserve(samples.size() * factor);
    for (std::size_t repeat = 0; repeat < factor; ++repeat) {
        for (const Sample& sample : samples) expanded.push_back(sample);
    }
    gsv::log::warn("样本 {} 条 < {}，按官方规则复制 x{} -> {} 条", samples.size(), kMinNum, factor, expanded.size());
    return expanded;
}

int save_features(const std::vector<Sample>& samples, const S1DataOptions& options, double seconds) {
    if (samples.empty()) {
        gsv::log::error("没有可用样本");
        return 1;
    }
    std::vector<torch::Tensor> tensors;
    std::vector<std::string> index_lines;
    tensors.reserve(samples.size() * 3);
    index_lines.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const Sample& sample = samples[i];
        tensors.push_back(sample.phones);
        tensors.push_back(sample.bert);
        tensors.push_back(sample.semantic);
        const int val_flag = (options.val_every > 0 && i % static_cast<std::size_t>(options.val_every) == 0) ? 1 : 0;
        index_lines.push_back(sample.name + "\t" + std::to_string(val_flag) + "\t" +
                              std::to_string(sample.phones.numel()) + "\t" +
                              std::to_string(sample.semantic.numel()));
    }
    std::filesystem::create_directories(options.out_dir);
    const std::filesystem::path features_path = options.out_dir / "features.pt";
    try {
        save_tensor_list_utf8(tensors, features_path);
    } catch (const std::exception& error) {
        gsv::log::error("保存 features.pt 失败: {}", error.what());
        return 1;
    }
    {
        std::ofstream out(options.out_dir / "index.tsv", std::ios::binary);
        for (const std::string& line : index_lines) out << line << "\n";
    }
    gsv::log::plain("== 完成：{} 条，features={}（{:.1f} MB），耗时 {:.1f}s ==", samples.size(),
                    gsv::utf8::to_utf8(features_path),
                    static_cast<double>(file_size_quiet(features_path)) / 1048576.0, seconds);
    return 0;
}

}  // namespace

int run_s1_build_data(const S1DataOptions& requested, const TrainingControl& control) {
    auto options = requested;
    options.exp_dir = core::clean_input_path(options.exp_dir);
    if (control.stop.stop_requested()) return kTrainingCancelled;
    gsv::model::initialize();
    core::Stopwatch timer;
    std::vector<Sample> samples;

    if (!options.exp_dir.empty()) {
        if (options.phoneme_path.empty() && options.semantic_path.empty()) warn_dataset_contents(options.exp_dir);
        // ------------------ A) 官方预处理产物入口 ------------------
        gsv::log::plain("== S1 数据特征构建（官方产物）：exp_dir={} ==", gsv::utf8::to_utf8(options.exp_dir));
        gsv::log::plain("过滤口径：官方 AR/data/dataset.py（max_sec={}s, hz={}Hz, phoneme/sec {:.1f}~{:.1f}，"
                        "phoneme<=max_sec*hz/2.5={:.1f}）",
                        options.max_sec, options.hz, options.min_ps_ratio, options.max_ps_ratio,
                        options.max_sec * options.hz / 2.5);
        std::vector<Name2TextEntry> phoneme_lines;
        std::vector<Name2SemanticEntry> semantic_lines;
        try {
            phoneme_lines = read_name2text(options.phoneme_path.empty() ? options.exp_dir / "2-name2text.txt" : options.phoneme_path);
            semantic_lines = read_name2semantic(options.semantic_path.empty() ? options.exp_dir / "6-name2semantic.tsv" : options.semantic_path);
        } catch (const std::exception& error) {
            gsv::log::error("{}", error.what());
            return 1;
        }
        if (phoneme_lines.empty() || semantic_lines.empty()) {
            gsv::log::error("官方产物缺失：2-name2text.txt={} 行，6-name2semantic.tsv={} 行",
                            phoneme_lines.size(), semantic_lines.size());
            return 1;
        }
        std::string symbol_error;
        const std::optional<SymbolTable> symbols_opt = SymbolTable::load(options.data_dir / "symbols.bin", &symbol_error);
        if (!symbols_opt.has_value()) {
            gsv::log::error("symbols.bin 加载失败: {}（--data-dir 应指向 out/models/frontend）", symbol_error);
            return 1;
        }
        const SymbolTable& symbols = *symbols_opt;

        std::unordered_map<std::string, const Name2TextEntry*> phoneme_data;
        phoneme_data.reserve(phoneme_lines.size());
        for (const Name2TextEntry& entry : phoneme_lines) phoneme_data.emplace(entry.name, &entry);

        std::size_t num_not_in = 0;
        std::size_t num_deleted_bigger = 0;
        std::size_t num_deleted_ps = 0;
        std::size_t bert_missing = 0;
        std::size_t bert_mismatch = 0;
        const auto bert_dir = (options.phoneme_path.empty() ? options.exp_dir : options.phoneme_path.parent_path()) / "3-bert";
        for (std::size_t i = 0; i < semantic_lines.size(); ++i) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            control.notify({.stage = TrainingStage::Features, .batch = i + 1, .batches = semantic_lines.size()});
            const auto& semantic_entry = semantic_lines[i];
            try {
                const auto phoneme_it = phoneme_data.find(semantic_entry.name);
                if (phoneme_it == phoneme_data.end()) {
                    ++num_not_in;
                    continue;
                }
                const std::vector<std::int64_t> semantic_ids = parse_int_list(semantic_entry.semantic);
                const std::int64_t ly = static_cast<std::int64_t>(semantic_ids.size());
                std::vector<std::int64_t> phone_ids;
                if (!symbols.map_phones(phoneme_it->second->phones, &phone_ids, &symbol_error)) {
                    ++num_not_in;
                    gsv::log::warn("{}: {}（按官方行为跳过该样本）", semantic_entry.name, symbol_error);
                    continue;
                }
                const std::int64_t lx = static_cast<std::int64_t>(phone_ids.size());
                const FilterResult filter = apply_official_filter(lx, ly, options);
                if (filter == FilterResult::too_long_semantic) {
                    ++num_deleted_bigger;
                    continue;
                }
                if (filter == FilterResult::too_long_phoneme || filter == FilterResult::bad_ratio) {
                    ++num_deleted_ps;
                    continue;
                }
                torch::Tensor bert;
                // 注意：name 是 UTF-8；fs::path 窄字符串构造按 ANSI 解释，必须走 utf8::to_path
                if (const std::optional<torch::Tensor> loaded =
                        try_load_tensor_utf8(bert_dir / gsv::utf8::to_path(semantic_entry.name + ".pt"));
                    loaded.has_value()) {
                    bert = loaded->to(torch::kFloat32);
                    if (bert.dim() == 3 && bert.size(0) == 1) bert = bert.squeeze(0);
                    if (bert.dim() != 2 || bert.size(0) != kBertDim || bert.size(1) != lx) {
                        ++bert_mismatch;
                        gsv::log::warn("{}: 3-bert 形状 {} 与 phones {} 不匹配（官方此处 AssertionError），跳过该样本",
                                       semantic_entry.name, gsv::model::shape_string(bert), lx);
                        continue;
                    }
                    bert = bert.contiguous();
                } else {
                    // 官方：flag=1 -> bert_feature=None -> collate 零填充
                    ++bert_missing;
                    bert = torch::zeros({kBertDim, lx}, torch::dtype(torch::kFloat32));
                }
                Sample sample;
                sample.name = semantic_entry.name;
                sample.phones = torch::from_blob(phone_ids.data(), {lx},
                                                 torch::TensorOptions().dtype(torch::kLong)).clone();
                sample.bert = std::move(bert);
                sample.semantic = torch::from_blob(const_cast<std::int64_t*>(semantic_ids.data()), {ly},
                                                   torch::TensorOptions().dtype(torch::kLong)).clone();
                samples.push_back(std::move(sample));
            } catch (const std::exception& error) {
                gsv::log::warn("{} 构建失败，跳过: {}", semantic_entry.name, error.what());
            }
        }
        gsv::log::plain("semantic 行 {}，phoneme 行 {}；not_in={}，超长 semantic={}，phoneme/比例过滤={}，"
                        "BERT 缺失置零={}，BERT 形状不符跳过={}；保留 {} 条",
                        semantic_lines.size(), phoneme_lines.size(), num_not_in, num_deleted_bigger, num_deleted_ps,
                        bert_missing, bert_mismatch, samples.size());
    } else {
        // ------------------ B) manifest fallback ------------------
        if (options.manifest.empty()) {
            gsv::log::error("--train-s1-data 需要 --exp-dir（官方产物）或 --manifest（fallback）");
            return 1;
        }
        gsv::log::plain("== S1 数据特征构建（manifest fallback）：manifest={} ==", gsv::utf8::to_utf8(options.manifest));
        const torch::Device device = options.cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        if (options.cuda && !torch::cuda::is_available()) {
            gsv::log::error("请求 CUDA，但当前驱动/显卡不可用");
            return 1;
        }
        const std::vector<Entry> entries = read_manifest(options.manifest);
        if (entries.empty()) {
            gsv::log::error("manifest 为空");
            return 1;
        }
        std::filesystem::create_directories(options.out_dir);

        frontend::Options frontend_options;
        frontend_options.data_dir = options.data_dir;
        frontend::Frontend text_frontend;
        if (auto error = frontend::Frontend::create(std::move(frontend_options), &text_frontend)) {
            gsv::log::error("前端加载失败: {} ({})", error->message, error->code);
            return 1;
        }
        gsv::model::ScriptModule ssl = gsv::model::ScriptModule::load(options.base_models / "ssl.pt");
        gsv::model::ScriptModule vq = gsv::model::ScriptModule::load(options.base_models / "vq.pt");
        gsv::model::ScriptModule bert_module = gsv::model::ScriptModule::load(options.base_models / "bert.pt");
        ssl.module().to(device);
        vq.module().to(device);

        std::size_t num_deleted_bigger = 0;
        std::size_t num_deleted_ps = 0;
        std::size_t failed = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (control.stop.stop_requested()) return kTrainingCancelled;
            const Entry& entry = entries[i];
            try {
                std::int64_t sample_rate = 0;
                torch::Tensor wav =
                    pipeline::load_wav_1n(gsv::utf8::to_path(entry.wav16k), &sample_rate, "训练音频");
                if (sample_rate != 16000) {
                    throw std::runtime_error("需要 16 kHz 音频，实际 " + std::to_string(sample_rate));
                }
                if (wav.size(1) < 1600) {
                    throw std::runtime_error("音频过短");
                }
                torch::Tensor ssl_feature = ssl.forward({wav.to(device)}).to(torch::kCPU);
                torch::Tensor semantic = codes_to_1d(vq.forward({ssl_feature.to(device)}));

                frontend::Chunk chunk;
                if (auto error = text_frontend.process(entry.text, frontend::Lang::zh, &chunk)) {
                    throw std::runtime_error("文本前端失败: " + error->message);
                }
                const pipeline::TextFeature feature = pipeline::build_text_feature(chunk, bert_module);
                const torch::Tensor phones = feature.phones.squeeze(0).to(torch::kLong).contiguous();
                const torch::Tensor bert_feature = feature.bert.t().contiguous();  // [1024, Lx]
                const std::int64_t lx = phones.numel();
                const std::int64_t ly = semantic.numel();
                if (lx <= 0 || ly <= 0) {
                    throw std::runtime_error("空音素/语义序列");
                }
                if (bert_feature.size(0) != kBertDim || bert_feature.size(1) != lx) {
                    throw std::runtime_error("bert 形状异常: " + gsv::model::shape_string(bert_feature));
                }
                const FilterResult filter = apply_official_filter(lx, ly, options);
                if (filter == FilterResult::too_long_semantic) {
                    ++num_deleted_bigger;
                    gsv::log::info("[{}/{}] {} 过滤：语义 token {} > max_sec*hz={:.0f}", i + 1, entries.size(),
                                   entry.name, ly, options.max_sec * options.hz);
                    continue;
                }
                if (filter == FilterResult::too_long_phoneme || filter == FilterResult::bad_ratio) {
                    ++num_deleted_ps;
                    gsv::log::info("[{}/{}] {} 过滤：phones={} semantic={}（phoneme/sec 或长度不满足官方区间）",
                                   i + 1, entries.size(), entry.name, lx, ly);
                    continue;
                }
                Sample sample;
                sample.name = entry.name;
                sample.phones = phones;
                sample.bert = bert_feature;
                sample.semantic = semantic;
                samples.push_back(std::move(sample));
                gsv::log::info("[{}/{}] {}: phones={} semantic={} ({:.2f}s)", i + 1, entries.size(), entry.name, lx, ly,
                               static_cast<double>(wav.size(1)) / 16000.0);
            } catch (const std::exception& error) {
                ++failed;
                gsv::log::warn("[{}/{}] 跳过 {}: {}", i + 1, entries.size(), entry.name, error.what());
            }
            if ((i + 1) % 20 == 0) {
                gsv::log::plain("进度 {}/{}（保留 {}，失败 {}，{:.1f}s）", i + 1, entries.size(), samples.size(), failed,
                                timer.elapsed());
            }
        }
        gsv::log::plain("manifest {} 条；超长 semantic 过滤 {}，phoneme/比例过滤 {}，失败 {}；保留 {} 条",
                        entries.size(), num_deleted_bigger, num_deleted_ps, failed, samples.size());
    }

    if (control.stop.stop_requested()) return kTrainingCancelled;
    samples = duplicate_if_small(std::move(samples));
    return save_features(samples, options, timer.elapsed());
}

}  // namespace gsv::train
