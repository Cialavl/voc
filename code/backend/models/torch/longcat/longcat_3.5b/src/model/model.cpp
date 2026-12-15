module;
#include <torch/script.h>
#include "../../../../../../inference/backends/torch/script.h"
#include <torch/version.h>
#include <torch/utils.h>
#include <ATen/Tensor.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

module tvlib.longcat.model;
import std;
import tvlib.detail;
import tvlib.longcat.dit;
import tvlib.support;
import voc.inference.backends.torch.runtime;

extern "C++" {
namespace tvlib::detail {
namespace fs = std::filesystem;
namespace {

using Clock = std::chrono::high_resolution_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

// fs::path::string() 返回 ANSI/GBK；日志统一 UTF-8
std::string u8path(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

// /sdl 下 std::getenv 是 C4996 错误，统一走 _dupenv_s
std::optional<std::string> env_var(const char* key) {
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, key) != 0 || buf == nullptr) return std::nullopt;
    std::string value(buf);
    std::free(buf);
    return value;
}

// 异常安全：std::thread 处于 joinable 状态时析构 = std::terminate()；保证任何路径都先 join。
struct ThreadJoiner {
    std::thread& thread;
    ~ThreadJoiner() {
        if (thread.joinable()) thread.join();
    }
};

// 线程数：TVLIB_THREADS 可覆盖（调参用），兼容旧名 VOC_THREADS。
// 实测 SMT 全开 + OpenMP 反自旋最优
int tuned_thread_count() {
    for (const char* key : {"TVLIB_THREADS", "VOC_THREADS"}) {
        if (const auto s = env_var(key); s && !s->empty()) {
            const int v = std::atoi(s->c_str());
            if (v > 0 && v <= 64) return v;
        }
    }
    return static_cast<int>(std::thread::hardware_concurrency());
}

std::string shape_of(const at::Tensor& t) {
    std::string s = "[";
    for (std::int64_t i = 0; i < t.dim(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(t.size(i));
    }
    return s + "]";
}

} // namespace

std::string torch_version() { return TORCH_VERSION; }

void LongCatModel::load_models(const std::string& models_dir, const std::string& encoder,
                               const Events& events, std::stop_token stop) {
    voc::torch_backend::configure_cpu_runtime(tuned_thread_count(), 2);
    torch::manual_seed(1024);

    const fs::path models = to_path(models_dir);

    // 加载前统一列出缺失的 LongCat 模型文件。
    std::string missing;
    auto require_file = [&missing](const fs::path& path) {
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) return;
        missing += (missing.empty() ? "" : "、") + u8path(path);
    };
    require_file(models / "text_encoder.pt");
    require_file(models / encoder);
    require_file(models / "vae_decoder.pt");
    require_file(models / "umt5_spiece.model");
    if (!missing.empty()) throw std::runtime_error("模型文件缺失：" + missing);

    const ModelPackage pkg = find_dit_package(models_dir, events);
    max_latent_frames_ = pkg.latent_frames;
    max_text_tokens_ = pkg.text_tokens;
    report(events, Level::Info, std::format("  compiled: LT={} TL={}", max_latent_frames_, max_text_tokens_));

    text_encoder_.load_tokenizer(models, models_dir);

    if (stop.stop_requested()) return;

    // [3] DiT 与 [1] 并行加载：两者互不依赖，实测省 ~15s
    std::unique_ptr<DitRunner> dit;
    std::exception_ptr dit_error;
    std::thread dit_loader([&] {
        try {
            dit = std::make_unique<DitRunner>(pkg, events);
        } catch (...) {
            dit_error = std::current_exception();
        }
    });
    ThreadJoiner dit_join{dit_loader};   // 任何提前异常都先 join，否则 ~std::thread 直接 terminate

    report_stage(events, Stage::Loading);
    report(events, Level::Stage, "[1] 加载模型 ...");
    auto t0 = Clock::now();
    text_encoder_.load_model(models);
    vae_.load(models, encoder);
    report(events, Level::Info, std::format("  models ready ({:.0f}ms)", ms_since(t0)));

    report_stage(events, Stage::LoadingDit);
    report(events, Level::Stage, std::format("[3] AOT DiT：{} ...", pkg.dir));
    const auto dit_started = Clock::now();
    dit_loader.join();
    if (dit_error) std::rethrow_exception(dit_error);
    dit_ = std::move(dit);
    report(events, Level::Info, std::format("  dit ready（{:.1f}s）", ms_since(dit_started) / 1000.0));
}

VoicePrompt LongCatModel::load_voice(const std::string& voice_dir, const Events& events,
                                     std::stop_token stop) {
    const fs::path voice = to_path(voice_dir);
    if (!fs::exists(voice / "profile.pt"))
        throw std::runtime_error("音色包缺少 profile.pt：" + voice_dir);
    if (!fs::exists(voice / "source.txt"))
        throw std::runtime_error("音色包缺少 source.txt：" + voice_dir);
    if (!dit_) throw std::runtime_error("音色包加载前必须先加载模型（load_models）");

    // —— 音色包：参考音张量 + 参考台词（读盘 ~30ms，先进内存）——
    auto pack = voc::torch_backend::load_script(voice / "profile.pt", torch::kCPU);
    const auto prompt_wav = pack.attr("prompt_wav").toTensor();
    prompt_frames_ = pack.attr("prompt_dur").toTensor().item<std::int64_t>();
    // read_text_file 收 UTF-8 路径；.string() 是 ANSI，这里必须用 u8path 回退
    prompt_text_ = read_text_file(u8path(voice / "source.txt"));
    prompt_seconds_ = static_cast<double>(prompt_frames_) * text::kFrameSeconds;

    if (stop.stop_requested()) return {prompt_text_, prompt_frames_, prompt_seconds_};

    report_stage(events, Stage::Encoding);
    report(events, Level::Stage, "[2] 编码参考音 ...");
    auto t0 = Clock::now();
    {
        torch::NoGradGuard nograd;
        const auto latent = vae_.encode(prompt_wav);
        if (latent.size(2) != prompt_frames_)
            throw std::runtime_error(std::format("参考音帧数不一致：profile={} latent={}", prompt_frames_,
                                                latent.size(2)));
        prompt_latent_ = latent.permute({0, 2, 1}).contiguous();
    }
    report(events, Level::Info, std::format("  latent{} ({:.0f}ms)", shape_of(prompt_latent_), ms_since(t0)));
    report(events, Level::Info,
           std::format("  prompt_text = \"{}\"  prompt_dur = {} 帧（{:.1f}s）", prompt_text_, prompt_frames_,
                       prompt_seconds_));

    // 参考音尾部噪声与生成段共用同一条噪声轨迹（与参考实现一致）
    const auto noise = torch::randn({1, max_latent_frames_, kLatentDim});
    prompt_noise_ = noise.slice(1, 0, prompt_frames_).clone();

    return VoicePrompt{prompt_text_, prompt_frames_, prompt_seconds_};
}

VoicePrompt LongCatModel::initialize(const std::string& models_dir, const std::string& encoder,
                                     const std::string& voice_dir, const Events& events,
                                     std::stop_token stop) {
    load_models(models_dir, encoder, events, stop);
    if (stop.stop_requested()) return {prompt_text_, prompt_frames_, prompt_seconds_};
    return load_voice(voice_dir, events, stop);
}

void LongCatModel::prepare_run() { torch::manual_seed(1024); }

double LongCatModel::speech_ratio() const {
    const double prompt_estimate = text::approx_seconds(prompt_text_, 1e9);
    if (prompt_estimate <= 1e-6 || prompt_seconds_ <= 0.0) return 1.0;
    // 参考音实际时长 / 文本估价：>1 = 参考说话偏慢，生成同样文字要多留时长。
    // 下界固定 1.0：实测按参考音「偏快」缩短生成时长会把段尾的真话裁掉（参考音语速 ≠ 生成语速），
    // 宁可多生成一点、解码后由 trim_tail 裁掉尾部静音；上界 1.5 防止个别参考音把预算抬得离谱。
    return std::clamp(prompt_seconds_ / prompt_estimate, 1.0, 1.5);
}

std::int64_t LongCatModel::count_tokens(std::string_view gen_text) const {
    return text_encoder_.count_tokens(prompt_text_ + " " + std::string(gen_text));
}

std::int64_t LongCatModel::frames_for_text(std::string_view chunk) const {
    const std::int64_t max_frames = max_gen_frames();
    if (max_frames <= 0) return 0;
    return text::planned_frames(text::approx_seconds(chunk, 1e9) * speech_ratio(), max_frames);
}

text::TextPlan LongCatModel::plan_text(std::string_view gen_text, const Events& events) {
    if (prompt_frames_ >= max_latent_frames_)
        throw std::runtime_error(std::format("参考音过长：参考音 {} 帧 >= 上下文 {} 帧", prompt_frames_,
                                            max_latent_frames_));

    text::PlanLimits limits;
    limits.max_latent_frames = max_latent_frames_;
    limits.prompt_frames = prompt_frames_;
    limits.max_text_tokens = max_text_tokens_;
    limits.speed_ratio = speech_ratio();

    const auto count = [this](std::string_view text) { return count_tokens(text); };
    text::TextPlan plan = text::make_plan(limits, gen_text, count);
    if (plan.chunks.empty()) throw std::runtime_error("切分后没有可生成的文本");

    report(events, Level::Info,
           std::format("  [plan] {} 字 · {} 段 · 预计 {:.1f}s · 语速×{:.2f} · 单段上限 {:.1f}s", utf8_count(gen_text),
                       plan.chunks.size(), plan.total_seconds, plan.speed_ratio, plan.max_chunk_seconds));
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        const auto& c = plan.chunks[i];
        report(events, Level::Info,
               std::format("    [{}/{}] {} 字 · {:.1f}s · {} 帧 · token={}", i + 1, plan.chunks.size(),
                           utf8_count(c.text), c.seconds, c.frames, count_tokens(c.text)));
    }
    // 超长句只能拆：给出明确提示（这不是丢字，是分两段读）
    if (plan.oversized_sentences > 0) {
        report(events, Level::Warning,
               std::format("  [warn] {} 个句子超过单段上限（{:.1f}s），已优先在标点处拆开"
                           "（标点断句 {} 处 / 按字符硬切 {} 处），整段台词不丢字",
                           plan.oversized_sentences, plan.max_chunk_seconds, plan.clause_splits,
                           plan.hard_splits));
    } else if (plan.hard_splits > 0) {
        report(events, Level::Warning,
               std::format("  [warn] 无标点可依，硬切 {} 处（不丢字）", plan.hard_splits));
    }
    return plan;
}

std::unique_ptr<Backend> make_backend() { return std::make_unique<LongCatModel>(); }

} // namespace tvlib::detail
} // extern "C++"
