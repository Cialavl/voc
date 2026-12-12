export module gsv.training.dataset;
import std;
import gsv.training.control;
import gsv.training.data;

export extern "C++" {

namespace gsv::train {

void print_annotate_usage();
int run_annotate_cli(std::span<char*> args, const AnnotationView& view);

}  // namespace gsv::train

// ============================================================================
// gsv_cpp —— src/train/batch_prefetch.hpp
//
// 训练数据加载并行（官方 DataLoader num_workers=4 + persistent_workers + prefetch_factor=2：
// s2_train_v3_lora.py:136-150；AR/data/data_module.py:57-60）。
// C++ 训练特征已在内存（features.pt），"加载"= make_batch 的 pad/copy + 搬设备；
// 这里用 workers 个后台线程 + 有界窗口（workers*2）预取，按 batch 下标顺序交付，
// 保证与单线程完全相同的 batch 内容（产物逐字节一致），只是把 CPU 组装与 GPU 计算重叠。
// 本头文件不 include torch（Batch 是模板参数）。
// ============================================================================

namespace gsv::train {

template <typename Batch>
class BatchPrefetcher {
public:
    BatchPrefetcher() = default;
    ~BatchPrefetcher() { stop(); }
    BatchPrefetcher(const BatchPrefetcher&) = delete;
    BatchPrefetcher& operator=(const BatchPrefetcher&) = delete;

    // batch_count 个 batch；loader(i) 产出第 i 个 batch。workers<=0 时退化为同步调用。
    void start(std::size_t batch_count, int workers, std::function<Batch(std::size_t)> loader) {
        stop();
        // stop() 会把 stopping_ 置 true；复用对象时必须复位，否则 worker 立即退出、get() 永久等待（死锁）。
        stopping_ = false;
        loader_ = std::move(loader);
        batch_count_ = batch_count;
        workers_ = workers > 0 ? workers : 0;
        next_ = 0;
        consumed_ = 0;
        error_ = nullptr;
        if (workers_ == 0 || batch_count_ == 0) return;
        slots_.clear();
        slots_.resize(batch_count_);
        ready_ = std::vector<char>(batch_count_, 0);
        window_ = static_cast<std::size_t>(workers_) * 2;
        for (int i = 0; i < workers_; ++i) {
            threads_.emplace_back([this] { worker(); });
        }
    }

    [[nodiscard]] bool enabled() const { return workers_ > 0; }

    // 取第 index 个 batch（阻塞等待该 batch 就绪）
    Batch get(std::size_t index) {
        if (workers_ == 0) return loader_(index);
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this, index] { return ready_[index] != 0 || error_ != nullptr; });
        if (error_ != nullptr) std::rethrow_exception(error_);
        Batch batch = std::move(slots_[index]);
        slots_[index] = Batch{};
        consumed_ = index + 1;
        lock.unlock();
        condition_.notify_all();
        return batch;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        condition_.notify_all();
        for (auto& thread : threads_) {
            if (thread.joinable()) thread.join();
        }
        threads_.clear();
        workers_ = 0;
        slots_.clear();
        ready_.clear();
        loader_ = nullptr;
    }

private:
    void worker() {
        for (;;) {
            std::size_t index = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [this] {
                    return stopping_ || error_ != nullptr ||
                           (next_ < batch_count_ && next_ < consumed_ + window_);
                });
                if (stopping_ || error_ != nullptr || next_ >= batch_count_) return;
                index = next_++;
            }
            try {
                Batch batch = loader_(index);
                std::lock_guard<std::mutex> lock(mutex_);
                slots_[index] = std::move(batch);
                ready_[index] = 1;
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_ == nullptr) error_ = std::current_exception();
            }
            condition_.notify_all();
        }
    }

    std::function<Batch(std::size_t)> loader_;
    std::vector<Batch> slots_;
    std::vector<char> ready_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::size_t batch_count_ = 0;
    std::size_t next_ = 0;
    std::size_t consumed_ = 0;
    std::size_t window_ = 0;
    int workers_ = 0;
    bool stopping_ = false;
    std::exception_ptr error_;
};

}  // namespace gsv::train

namespace gsv::train {

// Linear-phase 32 kHz -> 16 kHz lowpass used by librosa's soxr_hq.
// One side of the symmetric response, measured from even/odd impulses with
// libsoxr 0.1.3-14-ga66f3ee. At this fixed 2:1 ratio one phase is sufficient.
inline constexpr std::array<float, 201> kHubertDecimator = {
    4.7843587399e-01f, 3.1752711535e-01f, 2.1483934484e-02f, -1.0376473889e-01f, -2.1244768985e-02f,
    5.9796467423e-02f, 2.0850462839e-02f, -4.0127849206e-02f, -2.0307363942e-02f, 2.8608452529e-02f,
    1.9624168053e-02f, -2.0845245570e-02f, -1.8811717629e-02f, 1.5157148708e-02f, 1.7882765271e-02f,
    -1.0765793733e-02f, -1.6851707362e-02f, 7.2631966323e-03f, 1.5734273940e-02f, -4.4155798387e-03f,
    -1.4547174796e-02f, 2.0792421419e-03f, 1.3307779562e-02f, -1.6030813276e-04f, -1.2033747509e-02f,
    -1.4061704278e-03f, 1.0742680170e-02f, 2.6677952847e-03f, -9.4517790712e-03f, -3.6615077406e-03f,
    8.1775262952e-03f, 4.4176341034e-03f, -6.9353859872e-03f, -4.9623493105e-03f, 5.7395279873e-03f,
    5.3191937041e-03f, -4.6026529744e-03f, -5.5100135505e-03f, 3.5357511370e-03f, 5.5554918945e-03f,
    -2.5480031036e-03f, -5.4754330777e-03f, 1.6466847155e-03f, 5.2888877690e-03f, -8.3711952902e-04f,
    -5.0141587853e-03f, 1.2269377476e-04f, 4.6687494032e-03f, 4.9510251847e-04f, -4.2692453135e-03f,
    -1.0165761923e-03f, 3.8311994867e-03f, 1.4437142527e-03f, -3.3690214623e-03f, -1.7800232163e-03f,
    2.8958411422e-03f, 2.0303481724e-03f, -2.4234146113e-03f, -2.2006604122e-03f, 1.9620617386e-03f,
    2.2978615016e-03f, -1.5206028474e-03f, -2.3295497522e-03f, 1.1063442798e-03f, 2.3038065992e-03f,
    -7.2509582969e-04f, -2.2289622575e-03f, 3.8118359225e-04f, 2.1134265698e-03f, -7.7558226621e-05f,
    -1.9654657226e-03f, -1.8414908845e-04f, 1.7930478789e-03f, 4.0350577910e-04f, -1.6036926536e-03f,
    -5.8113300474e-04f, 1.4043406700e-03f, 7.1859813761e-04f, -1.2012666557e-03f, -8.1823323853e-04f,
    9.9999690428e-04f, 8.8300506468e-04f, -8.0527743557e-04f, -9.1635514400e-04f, 6.2103246455e-04f,
    9.2205443070e-04f, -4.5037450036e-04f, -9.0406215168e-04f, 2.9563924181e-04f, 8.6640345398e-04f,
    -1.5841083950e-04f, -8.1304257037e-04f, 3.9579717850e-05f, 7.4779862189e-04f, 6.0580339778e-05f,
    -6.7425708403e-04f, -1.4235267736e-04f, 5.9567723656e-04f, 2.0646113262e-04f, -5.1500840345e-04f,
    -2.5403412292e-04f, 4.3477908184e-04f, 2.8647814179e-04f, -3.5712485260e-04f, -3.0540817534e-04f,
    2.8377588023e-04f, 3.1258199306e-04f, -2.1606693917e-04f, -3.0980551674e-04f, 1.5494844411e-04f,
    2.9889029975e-04f, -1.0102810484e-04f, -2.8159152134e-04f, 5.4590040236e-05f, 2.5956411264e-04f,
    -1.5656514734e-05f, -2.3432222224e-04f, -1.5988774066e-05f, 2.0722059708e-04f, 4.0753486246e-05f,
    -1.7943494458e-04f, -5.9184691054e-05f, 1.5195606829e-04f, 7.1927443059e-05f, -1.2558417802e-04f,
    -7.9698336776e-05f, 1.0093913443e-04f, 8.3250255557e-05f, -7.8460125224e-05f, -8.3304574218e-05f,
    5.8458019339e-05f, 8.0604986579e-05f, -4.1067480197e-05f, -7.5810203271e-05f, 2.6324964892e-05f,
    6.9538837124e-05f, -1.4163622836e-05f, -6.2324743340e-05f, 4.4497103318e-06f, 5.4638039728e-05f,
    3.0267582360e-06f, -4.6864284741e-05f, -8.5039373516e-06f, 3.9307346015e-05f, 1.2246071492e-05f,
    -3.2197774999e-05f, -1.4521554931e-05f, 2.5704590371e-05f, 1.5597827769e-05f, -1.9933586373e-05f,
    -1.5732792235e-05f, 1.4932149043e-05f, 1.5157731468e-05f, -1.0706995454e-05f, -1.4079137145e-05f,
    7.2378315963e-06f, 1.2678235180e-05f, -4.4734979383e-06f, -1.1100512893e-05f, 2.3445263651e-06f,
    9.4712872851e-06f, -7.7189150716e-07f, -7.8789926192e-06f, -3.3777399722e-07f, 6.3871416387e-06f,
    1.0500264125e-06f, -5.0462210766e-06f, -1.4594435811e-06f, 3.8752607452e-06f, 1.6357174673e-06f,
    -2.8894551178e-06f, -1.6440705508e-06f, 2.0797914431e-06f, 1.5378215039e-06f, -1.4355807139e-06f,
    -1.3600673583e-06f, 9.4388772709e-07f, 1.1507491990e-06f, -5.8007998405e-07f, -9.3446675464e-07f,
    3.2358636304e-07f, 7.2704798981e-07f, -1.5333397130e-07f, -5.4450495668e-07f, 4.5076061994e-08f,
    3.8630278709e-07f, 1.1046496162e-08f, -2.6034541634e-07f, -3.4260366988e-08f, 1.6822131244e-07f,
    4.0589556605e-08f, -1.0072474765e-07f, -4.1456502231e-08f, 4.6985968893e-08f, 2.5807931792e-08f,
    -9.1774579047e-09f, 5.7091711914e-10f, 6.6082181949e-09f, -5.1951116742e-09f, -1.6464239971e-09f,
    9.1124130464e-09f,
};

}  // namespace gsv::train

namespace gsv::train {

void print_prepare_dataset_usage();
std::vector<std::string> dataset_device_names(const PrepareDatasetOptions &options);
PrepareDatasetResult prepare_dataset(const PrepareDatasetOptions &options, const std::function<bool()> &cancelled,
                                     const std::function<void(const DatasetProgress &)> &progress);
int run_prepare_dataset_cli(std::span<char*> args);

}  // namespace gsv::train
// ============================================================================
// gsv_cpp —— src/train/s1_data.hpp
//
// S1（GPT/AR）微调：训练数据特征构建（真实音频 -> 训练张量）
//
// 入口 A（推荐，口官方预处理产物）：--train-s1-data --exp-dir <exp> --out <dir>
//   读 2-name2text.txt（phones）+ 3-bert/<name>.pt（音素级 BERT）+ 6-name2semantic.tsv
//   （25Hz 语义 token），并完整复刻官方 AR/data/dataset.py::Text2SemanticDataset 的过滤：
//     * semantic 帧数 > max_sec*hz（54s*25Hz=1350）丢弃
//     * phoneme 数 > max_sec*hz/2.5（=540）丢弃
//     * phoneme/sec 不在 [min_ps_ratio=3, max_ps_ratio=25] 丢弃
//     * 过滤后 <100 条时按 max(2, int(100/n)) 复制（dataset.py:179-188）
//     * 3-bert 缺失 -> BERT 特征置零（dataset.py:224-231 + collate 零填充）
//
// 入口 B（fallback）：--train-s1-data --manifest <manifest.tsv> --out <dir>
//   manifest.tsv 每行：name<TAB>text<TAB>wav16k_path（前端就地出 phones/bert，ssl.pt+vq.pt 出语义）
//   —— 除 BERT/语义的来源不同外，过滤规则与入口 A 完全一致。
//
// 产物：
//   features.pt   平铺 tensor 序列 [phones_i, bert_i, semantic_i] * N
//                   phones     int64 [Lx]
//                   bert       fp32  [1024, Lx]（已按 word2ph 展开到音素级；缺失时全 0）
//                   semantic   int64 [Ly]（VQ 语义 token，25 Hz）
//   index.tsv     name<TAB>val_flag<TAB>phones_len<TAB>semantic_len
// ============================================================================

namespace gsv::train {

struct S1DataOptions {
    // 二选一：exp_dir 优先；为空时走 manifest
    std::filesystem::path exp_dir;      // 官方预处理产物（2-name2text / 3-bert / 6-name2semantic）
    std::filesystem::path manifest;     // fallback manifest.tsv
    std::filesystem::path base_models;  // ssl.pt / vq.pt / bert.pt 所在目录（默认 v5turbo）
    std::filesystem::path data_dir;     // 前端数据目录（默认 out/models/frontend；symbols.bin 也在这里）
    std::filesystem::path out_dir;      // features.pt + index.tsv
    bool cuda = false;                  // SSL/VQ 是否放 GPU（bert 固定 CPU；exp-dir 模式不使用模型）
    int val_every = 10;                 // 每 N 条取 1 条做验证集（0 = 不取；本地便利，官方无 val split）

    // 官方 AR/data/dataset.py 过滤参数（GPT_SoVITS/configs/s1longer-v2.yaml: max_sec=54；
    // hz=25 来自 webui 设置的 os.environ["hz"]="25hz"）
    double max_sec = 54.0;
    double hz = 25.0;
    double min_ps_ratio = 3.0;
    double max_ps_ratio = 25.0;
    std::filesystem::path phoneme_path, semantic_path;
};

int run_s1_build_data(const S1DataOptions& options, const TrainingControl& control = {});

}  // namespace gsv::train
// ============================================================================
// gsv_cpp —— src/train/s2_data.hpp
//
// S2（SoVITS v5turbo / SynthesizerTrnV3）训练特征构建：
//   A) 官方预处理产物入口（推荐，与官方 loader 逐环节一致）：
//      --train-s2-data --exp-dir <官方 exp 目录> --out <dir>
//      读 2-name2text.txt / 4-cnhubert/<name>.pt / 5-wav32k/<name>.wav，
//      与 module/data_utils.py::TextAudioSpeakerLoaderV4 完全同口径（谱/ mel/时长过滤）
//   B) manifest fallback（无官方产物时）：
//      --train-s2-data --manifest <manifest_s2.tsv> [--models v5turbo] --out <dir>
//      manifest_s2.tsv：name<TAB>text<TAB>wav16k<TAB>wav24k<TAB>wav32k
//      （v4 profile 只用 16k/32k；v3 profile 额外用 24k）
//
// mel 口径（官方 module/data_utils.py:603-608,634-646；TTS.py:159-171）：
//   v4（默认，v4/v5 训练与 v5 推理 mel2 同源）：
//       mel  = 32k / n_fft=1280 / hop=320 / win=1280 / 100 mels / fmin=0 / fmax=None -> 100Hz
//       spec = 32k / n_fft=2048 / hop=640  / win=2048   -> 50Hz（ref_enc 输入 y）
//   v3（历史兼容，TextAudioSpeakerLoaderV3 / TTS.py::mel_fn）：
//       mel  = 24k / n_fft=1024 / hop=256 / win=1024 / 100 mels -> 93.75Hz
//       spec 仍是 32k/2048/640（y 用于 ref_enc，与版本无关）
//   mel = log(clamp(mel_basis @ |STFT|, 1e-5))，再 norm_spec: (x+12)/14*2-1
//
// 产物 features.pt：平铺 [ssl, y(spec), mel, text] * N
//   ssl   [1,768,T]   50Hz（exp-dir：4-cnhubert 原样；manifest：ssl.pt 前向）
//   y     [1,1025,T]  32k 线性频谱（n_fft=2048 / hop=640，raw magnitude）
//   mel   [1,100,Tm]  v4=100Hz（32k/320）或 v3=93.75Hz（24k/256），norm 到 [-1,1]
//   text  [L]         int64 音素 id（symbols2）
// index.tsv 的前五列为 name、val_flag、T、Tm、L。官方实验目录另存复制次数及采样桶长度。
// ============================================================================

namespace gsv::train {

// mel 口径（对应官方两个 loader）
enum class S2MelProfile {
    v4_32k,  // 默认：TextAudioSpeakerLoaderV4 / TTS.py::mel_fn_v4（v5 训练 + 推理 mel2）
    v3_24k,  // 历史兼容：TextAudioSpeakerLoaderV3 / TTS.py::mel_fn
};

struct S2MelConfig {
    std::int64_t sample_rate = 32000;
    std::int64_t n_fft = 1280;
    std::int64_t hop = 320;
    std::int64_t win = 1280;
    std::int64_t n_mels = 100;
    double fmin = 0.0;
    double fmax = 0.0;  // 0 = None（nyquist）；官方 librosa.filters.mel(fmax=None)
};

const S2MelConfig& s2_mel_config(S2MelProfile profile);
const char* s2_mel_profile_name(S2MelProfile profile);
std::optional<S2MelProfile> parse_s2_mel_profile(std::string_view text);
// mel 基矩阵的 bin 数（n_fft/2+1）：v4=641、v3=513
std::int64_t s2_mel_bins(S2MelProfile profile);
// C++ tools/py/export_mel_basis.py 生成的默认文件名
const char* s2_mel_basis_filename(S2MelProfile profile);

struct S2DataOptions {
    // 二选一：exp_dir 优先；为空时走 manifest
    std::filesystem::path exp_dir;   // 官方预处理产物目录
    std::filesystem::path manifest;  // fallback manifest_s2.tsv
    std::filesystem::path base_models;  // ssl.pt 所在目录（manifest 模式用）
    std::filesystem::path data_dir;     // 前端数据目录（symbols.bin 也在这里）
    std::filesystem::path out_dir;
    std::filesystem::path mel_basis;    // [100, bins] fp32 raw bin（export_mel_basis.py 生成）
    S2MelProfile profile = S2MelProfile::v4_32k;
    bool cuda = false;
    int val_every = 10;
    // 官方 loader 时长过滤：0.6 < duration < 54（TextAudioSpeakerLoaderV4:580-593）
    double min_sec = 0.6;
    double max_sec = 54.0;
};

int run_s2_build_data(const S2DataOptions& options, const TrainingControl& control = {});

// 口径对拍用：把同一 wav 的 spec / mel 中间量 dump 成 torch 存档（Python 官方实现逐位对比）
//   输出 dict 顺序：spec [1025,T] / mel_spec [bins,Tm]（matmul 前线性幅度）/
//                   mel_log [100,Tm]（log 压缩后）/ mel_norm [100,Tm]（norm_spec 后）
struct S2ParityDumpOptions {
    std::filesystem::path wav;
    std::filesystem::path out;
    std::filesystem::path mel_basis;
    S2MelProfile profile = S2MelProfile::v4_32k;
};

int run_s2_parity_dump(const S2ParityDumpOptions& options);

}  // namespace gsv::train
namespace gsv::train {

void print_slice_audio_usage();
int run_slice_audio_cli(std::span<char*> args);

}  // namespace gsv::train

}
