export module voc.data.rvc_manifest;
import std;
import rvc.train;

export extern "C++" {
namespace rvc::train {
struct ManifestEntry {
    std::string feats;
    std::string src;
    double duration = 0.0;
    std::int64_t hubert_frames = 0;
    std::int64_t spec_frames = 0;
    /// 多说话人数据集：该段所属 speaker id（单说话人恒 0；旧 manifest 无该字段时按 0 读取）。
    std::int64_t speaker_id = 0;
    /// 该段预处理后音频的 RMS（sqrt(mean(x^2))，float64 计算）；旧 manifest 缺字段时为 0。
    double rms = 0.0;
    /// 该段预处理后 48k 波形长度 [N]；旧 manifest 无此字段时为空（不读 waveform）。
    std::vector<std::int64_t> audio_shape;
    /// 预处理清单和含训练重复的最终清单记录分块位置，供官方布局和索引分组使用。
    ///   chunk_index = 该输入音频内第几个 chunk（官方命名 <input_index>_<chunk_index> 的后半段）；
    ///   repeat_index / repeat = 多说话人 repeat 展开的序号与总次数（官方 filelist 用 repeat 重复行）；
    ///   output_key = 多说话人清单里的官方 output_key（官方命名 ms%04d_s%03d_<sha1>_<chunk>）；
    /// 旧预处理清单没有这些字段时按 chunk_index=0/repeat_index=0/repeat=1/output_key 空读取。
    std::int64_t chunk_index = 0;
    std::int64_t repeat_index = 0;
    std::int64_t repeat = 1;
    std::string output_key;
};

/// P0-3：数据集 mel 口径（spec 的语义）。旧 manifest 没有该节 → std::nullopt，
/// load_sample 会拒绝（需要重建数据集）。
struct MelManifest {
    std::int64_t n_fft = 0;
    std::int64_t hop_length = 0;
    std::int64_t win_length = 0;
    std::int64_t n_mels = 0;
    double fmin = 0.0;
    double fmax = 0.0;
    bool center = true;
};

struct Manifest {
    bool has_training_mute = false;
    int sample_rate = 0;
    bool if_f0 = true;
    std::string f0_method = "rmvpe";
    std::string feature_version;
    std::int64_t hubert_dim = 0;
    /// P0-3 起记录；nullopt = P0-3 之前构建的旧数据集（mel 口径可能是 center=True/1e-5/128）。
    std::optional<MelManifest> mel;
    bool highpass = true;
    bool normalize = true;
    bool official_slicer = false;
    double official_per_seconds = 3.7;
    double official_overlap_seconds = 0.3;
    double official_tail_seconds = 4.0;
    /// 多说话人数据集：true 时写 speakers 与每条样本的 speaker_id。
    bool multispeaker = false;
    std::vector<SpeakerInfo> speakers;
    std::vector<ManifestEntry> samples;
};

std::expected<void, std::string> write_manifest(const std::filesystem::path& path,
    const Manifest& manifest, bool preprocessed = false);
std::expected<Manifest, std::string> read_manifest(const std::filesystem::path& path, bool preprocessed = false);

inline constexpr auto kStageRecord = ".rvc-stage.json";
struct StageRecord {
    std::map<std::string, std::string, std::less<>> fields;
    bool combined = false;
    bool empty() const { return fields.empty() && !combined; }
    const std::string& require(std::string_view key) const {
        auto it = fields.find(key);
        if (it == fields.end()) throw std::runtime_error("manifest 缺少字段：" + std::string(key));
        return it->second;
    }
};
StageRecord read_stage_record(const std::filesystem::path& directory);
void write_stage_record(const std::filesystem::path& directory, const StageRecord& record);
} // namespace rvc::train
}
