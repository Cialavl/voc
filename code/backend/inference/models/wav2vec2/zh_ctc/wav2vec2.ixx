export module voc.models.wav2vec2.zh_ctc.wav2vec2;
import std;

export extern "C++" {

// wav2vec2 CTC 前端（方案 C）：用 libtorch 公共 API 手写前向，配合已知台词做 CTC 强制对齐。
// 模型：jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn（Wav2Vec2ForCTC，16kHz）

namespace voc::vocsp {

// 读取 HF 的 vocab.json（token → id），返回 id → token
bool load_vocab(const std::string& model_dir, std::vector<std::string>& id_to_token, std::string& error);

// CTC 贪心解码（用于自检：把某段音频的转写打出来跟 whisper 对比）
std::string greedy_decode(const std::vector<float>& log_probs, int frames, int vocab,
                          const std::vector<std::string>& id_to_token);

class Wav2Vec2Ctc {
public:
    ~Wav2Vec2Ctc();
    Wav2Vec2Ctc(const Wav2Vec2Ctc&) = delete;
    Wav2Vec2Ctc& operator=(const Wav2Vec2Ctc&) = delete;

    // model_dir：HF 缓存目录（需含 config.json / vocab.json / 权重）
    static std::unique_ptr<Wav2Vec2Ctc> load(const std::string& model_dir, std::string& error);

    // 参数名与形状（自检/排查用）
    std::string describe() const;

    // 输入 16kHz 单声道 → 每 ~20ms 一帧的 log-softmax（frames × vocab，行优先）
    bool log_probs(const std::vector<float>& mono_16k, std::vector<float>& out, int& frames,
                   std::string& error) const;

    int vocab_size() const;
    int frame_hop_samples() const { return 320; }   // 16kHz / 50fps

private:
    Wav2Vec2Ctc();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace voc::vocsp

}
