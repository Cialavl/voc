export module voc.compute.gsv.manifest;
import std;
import gsv.training.dataset;

export extern "C++" {

// ============================================================================
// gsv_cpp —— src/train/bucket_sampler.hpp
//
// 官方 S2 训练采样器 DistributedBucketSampler（GPT-SoVITS/GPT_SoVITS/module/data_utils.py:976-1071；
// s2_train_v3_lora.py:108-134 以 boundaries=[32,300,...,1000] 构造，shuffle=True）。
// 口径逐条复刻：
//   1) length = wav32k 字节数 / (2 * hop_length=640)（data_utils.py:590）= 32k spec 的 50Hz 帧数；
//   2) 按 boundaries 二分到桶；length <= 32 或 > 1000 的样本被**丢弃**（不在任何桶里）；
//   3) 空桶被移除（对应 boundary 一起移除）；
//   4) 每桶补到 num_replicas * batch_size 的整数倍（复制桶内下标）：
//        rem = (total_batch_size - len % total_batch_size) % total_batch_size
//   5) 每个 epoch：torch.Generator(manual_seed(epoch)) 对每桶 randperm，再对 batch 列表 randperm
//      （C++ 用同一 torch CPU 生成器，与 Python 逐 batch 可对拍）；
//   6) 每 batch_size 个下标一个 batch；num_replicas>1 时按 rank 切片（单进程 rank=0/1，本机单卡）。
// ============================================================================

namespace gsv::train {

struct BucketSamplerOptions {
    int batch_size = 1;
    // 官方 s2_train_v3_lora.py:111-130（1100..1900 被注释掉）
    std::vector<std::int64_t> boundaries{32, 300, 400, 500, 600, 700, 800, 900, 1000};
    bool shuffle = true;
    std::int64_t epoch = 0;  // 官方 DistributedSampler 用 epoch 播种（set_epoch）
    int num_replicas = 1;
    int rank = 0;
};

struct BucketSamplerResult {
    std::vector<std::vector<std::size_t>> batches;  // 每个 batch 的样本下标（已按官方顺序）
    std::vector<std::size_t> dropped;               // 落到 boundaries 之外的样本（官方直接丢弃）
    std::vector<std::int64_t> bucket_sizes;         // 每个有效桶的样本数（日志用）
};

struct SamplerRank {
    std::size_t index = 0;
    std::size_t count = 1;

    void validate(int batch) const {
        if (batch <= 0 || !count || index >= count)
            throw std::invalid_argument("训练批量或设备序号无效");
    }
};

using BatchIndices = std::vector<std::vector<std::size_t>>;
BatchIndices s1_batches(std::vector<std::size_t> order, std::span<const std::int64_t> lengths,
                        int batch, int epoch, SamplerRank rank, std::mt19937& rng);
BatchIndices sequential_batches(std::vector<std::size_t>& order, bool shuffle, int batch,
                                SamplerRank rank, std::mt19937& rng);
BucketSamplerResult build_bucket_batches(const std::vector<std::int64_t>& lengths,
                                         const BucketSamplerOptions& options);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/official_data.hpp
//
// 官方 GPT-SoVITS 预处理产物（prepare_datasets/*）读取工具，S1/S2 训练数据构建共用。
//
// 官方产物布局（<exp> = 用户给的 --exp-dir）：
//   2-name2text.txt          name \t phones \t word2ph \t norm_text
//   3-bert/<name>.pt         [1024, Lx] 音素级 BERT（fp16/fp32，随官方 is_half）
//   4-cnhubert/<name>.pt     [1, 768, T50] HuBERT SSL（fp16/fp32）
//   5-wav32k/<name>.wav      32k mono PCM16（官方 2-get-hubert-wav32k.py 幅度公式产物）
//   6-name2semantic.tsv      item_name \t semantic_audio（带表头，25Hz 语义 token）
// 其中 <name> 含 ".wav" 后缀（官方 4-cnhubert/<name>.pt、5-wav32k/<name> 的命名约定）。
//
// ============================================================================

namespace gsv::train {

// Report source-layout problems together before either training loader starts.
void warn_dataset_contents(const std::filesystem::path& experiment);

// 按 tab 切分一行（保留空字段，与官方 str.split("\t") 一致）
std::vector<std::string> split_tabs(const std::string& line);

// 2-name2text.txt 一行（官方 1-get-text.py 产物）
struct Name2TextEntry {
    std::string name;       // 含 ".wav" 后缀
    std::string phones;     // 空格分隔的音素符号（symbols2）
    std::string word2ph;    // 官方 str(list)；本工程不解析（3-bert 已按 word2ph 展开）
    std::string norm_text;
};

// 读取 2-name2text.txt；跳过空行与列数 != 4 的行（与官方 data_utils/dataset.py 一致）
std::vector<Name2TextEntry> read_name2text(const std::filesystem::path& path);

// 6-name2semantic.tsv 一行（官方 3-get-semantic.py 产物，带表头）
struct Name2SemanticEntry {
    std::string name;      // 含 ".wav" 后缀
    std::string semantic;  // 空格分隔的 int（25Hz 语义 token）
};

// 读取 6-name2semantic.tsv；自动跳过官方表头 item_name\tsemantic_audio
std::vector<Name2SemanticEntry> read_name2semantic(const std::filesystem::path& path);

// symbols2 符号表（out/models/frontend/symbols.bin，GSVF kind=1，732 项，id 序）
// 官方 cleaned_text_to_sequence 用 text.symbols2.symbols 的列表下标，两者必须一致。
class SymbolTable {
public:
    static std::optional<SymbolTable> load(const std::filesystem::path& symbols_bin, std::string* error);

    // 空格分隔的音素符号 -> int64 id。官方 _symbol_to_id_v2[symbol] 遇未知符号抛 KeyError
    //（loader 的 try/except 会跳过该样本）；这里返回 false 并填 error，调用方按跳过处理。
    bool map_phones(std::string_view phones_text, std::vector<std::int64_t>* ids, std::string* error) const;

    std::size_t size() const noexcept { return symbol_to_id_.size(); }
    std::int64_t unk_id() const noexcept { return unk_id_; }

private:
    std::unordered_map<std::string, std::int64_t> symbol_to_id_;
    std::int64_t unk_id_ = -1;
};

std::uintmax_t file_size_quiet(const std::filesystem::path& path);
struct S1Entry {
    std::string name;
    std::string text;
    std::string wav16k;
};

std::vector<S1Entry> read_s1_manifest(const std::filesystem::path& path);
// 官方 AR/data/dataset.py::Text2SemanticDataset.init_batch 的过滤（140-199）
enum class FilterResult { ok, too_long_semantic, too_long_phoneme, bad_ratio };

FilterResult apply_official_filter(std::int64_t phone_len, std::int64_t semantic_len, const S1DataOptions& options);
std::vector<std::int64_t> parse_int_list(std::string_view text);

struct S2Entry {
    std::string name;
    std::string text;
    std::string wav16k;
    std::string wav24k;
    std::string wav32k;
};

std::vector<S2Entry> read_s2_manifest(const std::filesystem::path& path);
double wav_file_duration(const std::filesystem::path& path, double sample_rate);

} // namespace gsv::train
}
