module;
#include <torch/types.h>

export module gsv.training.dataset.storage;
import std;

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
// 该头文件 include torch（只有训练/测试 TU 使用）。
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
// 本文件同时提供「UTF-8 路径安全」的 torch 存档读写：libtorch 的窄路径 API 按 ANSI
// 代码页解释字节，中文路径会打不开；这里统一走 std::ifstream/std::ofstream + istream
// 重载（torch::load/save 支持 stream）。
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

// ---- UTF-8 路径安全的 torch 存档（C++ torch::save 的 Python 兼容格式）----
torch::Tensor load_tensor_utf8(const std::filesystem::path& path);
std::optional<torch::Tensor> try_load_tensor_utf8(const std::filesystem::path& path);
void save_tensor_utf8(const torch::Tensor& tensor, const std::filesystem::path& path);
void save_tensor_list_utf8(const std::vector<torch::Tensor>& tensors, const std::filesystem::path& path);
std::vector<torch::Tensor> load_tensor_list_utf8(const std::filesystem::path& path);

// 文件字节数（官方 V4 loader 用 os.path.getsize 估时长）；不存在返回 0
std::uintmax_t file_size_quiet(const std::filesystem::path& path);

// ---- 跨语言验证：C++ torch::save 的张量列表 -> Python 可读 raw 格式 ----
// 背景：libtorch 的 OutputArchive 在 zip 里固定写 constants.pkl + code/__torch__.py，
// Python torch.load 会把它误判成 TorchScript 存档，无法直接读。为了和官方 Python
// 实现逐元素对拍，这里把张量列表落成 <out>/tensors.bin（小端 raw）+ <out>/tensors.json
// （每项 name/shape/dtype/offset/bytes）。纯验证用途，不改训练产物 features.pt 的格式。
struct RawExportOptions {
    std::filesystem::path features;  // C++ torch::save 的张量列表 .pt
    std::filesystem::path out_dir;   // tensors.bin + tensors.json
};
int export_tensor_list_raw(const RawExportOptions& options);

}  // namespace gsv::train

}
