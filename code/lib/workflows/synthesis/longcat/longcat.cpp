#include "lib/workflows/application.h"
#include "lib/workflows/support.h"
#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <filesystem>

namespace voc {

namespace {
// —— 生成进度区间 ——
// 切分完成（plan 事件）6%，采样结束 96%，保存前 98%，完成后 100%。
// 采样占绝大部分耗时，且每段帧数固定（DiT 上下文恒定）→ 每段耗时基本相同，
// 所以总进度 = (已完成段数 + 当前段步进) / 总段数，多段长文本也不会提前跑到 95%。
constexpr float kProgressPlan = 0.06f;
constexpr float kProgressSamplingEnd = 0.96f;

float sampling_progress(const RunState &run, int step) {
    if (run.chunks <= 0)
        return 0.0f;
    const int done_chunks = std::clamp(run.chunk > 0 ? run.chunk - 1 : 0, 0, run.chunks);
    const float in_chunk =
        run.steps > 0 ? std::clamp(static_cast<float>(step) / static_cast<float>(run.steps), 0.0f, 1.0f) : 0.0f;
    const float overall =
        std::clamp((static_cast<float>(done_chunks) + in_chunk) / static_cast<float>(run.chunks), 0.0f, 1.0f);
    return kProgressPlan + (kProgressSamplingEnd - kProgressPlan) * overall;
}

// 日志级别与 LogLine::level 一一对应（0 普通 … 5 成功）
int log_level(tvlib::Level level) {
    switch (level) {
    case tvlib::Level::Info:
        return 0;
    case tvlib::Level::Stage:
        return 1;
    case tvlib::Level::Step:
        return 2;
    case tvlib::Level::Warning:
        return 3;
    case tvlib::Level::Error:
        return 4;
    case tvlib::Level::Success:
        return 5;
    }
    return 0;
}

} // namespace
const char *phase_title(Phase p) {
    switch (p) {
    case Phase::Idle:
        return "待命";
    case Phase::Starting:
        return "启动引擎";
    case Phase::Loading:
        return "加载模型";
    case Phase::Encoding:
        return "编码参考音";
    case Phase::LoadingDit:
        return "载入 DiT";
    case Phase::Sampling:
        return "扩散采样";
    case Phase::Decoding:
        return "解码波形";
    case Phase::Saving:
        return "写入文件";
    case Phase::Done:
        return "完成";
    case Phase::Failed:
        return "失败";
    case Phase::Cancelled:
        return "已取消";
    }
    return "";
}

double RunState::now_seconds() { return now_since_start(); }
bool App::engine_ready() const { return models.longcat.ready && models.longcat.dir == cfg.models_dir; }

std::string App::model_summary() const {
    const auto &model = models.longcat;
    if (model.package.empty())
        return path_filename(cfg.models_dir);
    return std::format("{} · LT={} TL={}", model.package, model.lt, model.tl);
}

bool App::engine_loaded_current() const {
    if (!engine.ready())
        return false;
    const VoiceProfile *v = voice();
    return engine.models_dir == cfg.models_dir && engine.encoder == AppConfig::encoder_file(cfg.encoder) &&
           engine.voice_dir == (v ? v->dir : std::string());
}

bool App::can_load() const {
    return !runner.busy() && !factory.active() && engine_ready() && voice() && voice()->usable();
}

bool App::can_unload() const {
    // 只卸载「已就绪 + 引擎空闲」的模型：加载中/生成中由 runner 线程持有引擎，join 会卡 UI
    return engine.ready() && !runner.busy() && !factory.active();
}

bool App::unload_engine() {
    if (!can_unload()) {
        // 不可卸载的三种原因：未加载 / 加载或生成中 / 音色工厂占用
        if (!engine.ready())
            toast("模型尚未加载，无需卸载");
        else if (runner.busy())
            toast("正在加载或生成，请稍候再卸载模型");
        else
            toast("音色工厂运行中，结束后再卸载模型");
        return false;
    }
    if (!runner.release_async())
        return false;
    engine = EngineState{};
    toast("正在释放模型内存");
    return true;
}

bool App::load_engine(bool discard_previous) {
    if (runner.busy()) {
        toast("正在加载或生成，请稍候");
        return false;
    }
    if (factory.active()) {
        toast("音色工厂运行中，等它结束再加载模型");
        return false;
    }
    if (!engine_ready()) {
        toast("找不到模型：" + cfg.models_dir);
        return false;
    }
    const VoiceProfile *v = voice();
    if (!v || !v->usable()) {
        toast("请先选择一个可用的音色（加载时会编码参考音）");
        return false;
    }
    // 编码器文件缺失时回退默认
    if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1)))) {
        cfg.encoder = 0;
        append_log("提示：未找到 vae_encoder_mean.pt，已改用默认编码器 vae_encoder.pt", 3);
    }

    tvlib::Request req;
    req.models_dir = cfg.models_dir;
    req.voice_dir = v->dir;
    req.encoder = AppConfig::encoder_file(cfg.encoder);

    engine = EngineState{};
    engine.state = EngineState::State::Loading;
    engine.started_at = RunState::now_seconds();
    engine.progress = 0.02f;
    engine.stage_text = "准备加载";
    refresh_models();
    append_log("--- 加载模型 ---", 1);
    append_log("模型：" + model_summary(), 0);
    append_log("音色：" + v->name, 0);

    if (!runner.load(req, discard_previous)) {
        engine.state = EngineState::State::Failed;
        engine.error = "加载线程启动失败";
        engine.stage_text = "加载失败";
        toast("加载线程启动失败");
        return false;
    }
    set_status("正在加载模型 · " + v->name);
    return true;
}

bool App::reload_engine() {
    if (runner.busy()) {
        toast("正在加载或生成，请稍候");
        return false;
    }
    return load_engine(true);
}

void App::invalidate_engine(std::string reason) {
    if (engine.state == EngineState::State::Idle && !invalidate_pending_)
        return;
    invalidate_pending_ = true;
    invalidate_reason_ = std::move(reason);
    if (runner.busy()) {
        runner.cancel();
        append_log("模型状态已变化（" + invalidate_reason_ + "），正在停止当前任务…", 3);
        set_status("模型状态已变化，正在停止…");
    } else {
        flush_invalidate();
    }
}

void App::flush_invalidate() {
    if (!runner.release_async())
        return;
    invalidate_pending_ = false;
    engine = EngineState{};
    append_log("模型已卸载：" + invalidate_reason_ + "；请重新点击「加载模型」", 1);
    set_status("模型需重新加载：" + invalidate_reason_);
}

void App::apply_loaded(bool ok, bool cancelled, const std::string &error) {
    engine.done_at = RunState::now_seconds();

    if (ok) {
        const VoiceProfile *v = voice();
        engine.state = EngineState::State::Ready;
        engine.progress = 1.0f;
        engine.stage_text = "已就绪";
        engine.models_dir = cfg.models_dir;
        engine.voice_dir = v ? v->dir : std::string();
        engine.encoder = AppConfig::encoder_file(cfg.encoder);
        engine.error.clear();
        refresh_models();
        append_log("模型已就绪 · " + model_summary(), 5);
        toast("模型已就绪，可以开始生成");
        set_status("模型已就绪 · " + (v ? v->name : std::string("已加载")));
        return;
    }

    engine.progress = 0.0f;
    if (cancelled) {
        engine.state = EngineState::State::Idle;
        engine.stage_text = "已取消";
        append_log("模型加载已取消", 3);
        set_status("模型加载已取消");
        return;
    }
    if (invalidate_pending_) {
        flush_invalidate();
        return;
    }
    engine.state = EngineState::State::Failed;
    engine.error = error.empty() ? "加载失败" : error;
    engine.stage_text = "加载失败";
    pending_autorun = false;
    append_log("模型加载失败：" + engine.error, 4);
    toast("模型加载失败：" + engine.error);
    set_status("模型加载失败");
}

std::string App::text_trimmed() const {
    const std::string raw = script;
    return trim_copy(raw);
}

float App::estimate_seconds(const std::string &text) const {
    return static_cast<float>(tvlib::estimate_seconds(text));
}

// 不加载模型时的粗略段数：按模型包尺寸 + 「参考音最多 88 帧（7.5s）」估算单段容量。
// 实际段数以生成开始时的 plan 事件为准（那个用真实参考音帧数与分词器算）。
int App::estimate_chunks(const std::string &text) const {
    const int chars = static_cast<int>(utf8_count(text));
    if (chars <= 0)
        return 1;
    const int lt = models.longcat.lt > 0 ? models.longcat.lt : 256;
    const int prompt_frames = std::clamp(88, 0, std::max(0, lt - 24));
    const double capacity = static_cast<double>(lt - prompt_frames) * (2048.0 / 24000.0) * 0.95;
    const int per = std::max(1, static_cast<int>(capacity / 0.21));
    return std::max(1, (chars + per - 1) / per);
}

double App::eta_seconds() const {
    if (!run.active())
        return -1.0;
    if (run.phase == Phase::Sampling && run.steps > 0 && run.step_seconds > 0.0f) {
        const double step = run.step_seconds;
        const double decode = 1.0; // 每段 VAE 解码约 0.8~1.2s
        // step == 0 表示刚切到新一段（还没跑第一步）→ 本段按满步数算
        const int steps_left = run.step > 0 ? std::max(0, run.steps - run.step) : run.steps;
        const int chunks_left = std::max(0, run.chunks - run.chunk);
        // 剩余 = 本段剩余步 + 本段解码 + 之后每段（全部步 + 解码）
        return steps_left * step + decode + chunks_left * (run.steps * step + decode);
    }
    if (run.phase == Phase::LoadingDit)
        return 12.0;
    if (run.phase == Phase::Loading)
        return 18.0;
    return -1.0;
}

std::string App::suggested_out_name() const {
    const VoiceProfile *v = voice();
    std::string base = v ? v->name : std::string("output");
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%H%M%S", &tm);
    return base + "_" + stamp + ".wav";
}

bool App::can_run() const {
    return !run.active() && !engine.loading() && engine.ready() && engine_loaded_current() &&
           !text_trimmed().empty() && voice() && voice()->usable() && engine_ready();
}

bool App::start_run() {
    if (run.active())
        return false;
    if (engine.loading()) {
        toast("模型正在加载，请稍候");
        return false;
    }
    if (!engine.ready()) {
        toast("请先点击「加载模型」");
        return false;
    }
    if (!engine_loaded_current()) {
        invalidate_engine("模型 / 音色 / 编码器已变化");
        toast("模型 / 音色 / 编码器已变化，请重新加载模型");
        return false;
    }
    const std::string text = text_trimmed();
    if (text.empty()) {
        toast("台词为空，写点什么再生成吧");
        return false;
    }
    const VoiceProfile *v = voice();
    if (!v || !v->usable()) {
        toast("请选择一个可用的音色（需 profile.pt 与 source.wav）");
        return false;
    }
    if (!engine_ready()) {
        toast("找不到模型：" + cfg.models_dir);
        return false;
    }
    const std::string longcat_dir = path_join(cfg.output_dir, "longcat");
    ensure_directory(longcat_dir);

    std::string name = trim_copy(out_name);
    if (name.empty())
        name = suggested_out_name();
    if (path_extension(name) != ".wav")
        name += ".wav";
    const std::string out_path = path_join(longcat_dir, name);

    // 保险：编码器文件缺失时回退默认（start_run 之前用户可能删掉过文件）
    if (cfg.encoder == 1 && !path_exists(path_join(cfg.models_dir, AppConfig::encoder_file(1)))) {
        cfg.encoder = 0;
        toast("未找到 vae_encoder_mean.pt，已改用默认编码器");
    }

    tvlib::Request req;
    req.models_dir = cfg.models_dir;
    req.voice_dir = v->dir;
    req.text = text;
    req.out_wav = out_path;
    req.encoder = AppConfig::encoder_file(cfg.encoder);
    req.steps = cfg.steps;
    req.guidance = cfg.guidance;
    req.use_apg = cfg.method == 0;

    run = RunState{};
    run.phase = Phase::Starting;
    run.started_at = RunState::now_seconds();
    run.progress = 0.02f;
    run.steps = cfg.steps;
    run.out_path = out_path;
    append_log("--- 开始生成 ---", 1);
    append_log("音色：" + v->name, 1);
    append_log("步数 " + std::to_string(req.steps) + " · 引导 " + std::to_string(req.guidance) + " · " +
                   AppConfig::method_label(cfg.method),
               1);
    append_log("输出：" + out_path, 0);

    if (!runner.start(req)) {
        run.phase = Phase::Failed;
        run.error = "推理线程启动失败";
        toast("推理线程启动失败");
        return false;
    }
    cfg.save();
    set_status("生成中 · " + v->name);
    return true;
}

void App::cancel_run() {
    if (engine.loading()) {
        runner.cancel();
        engine.stage_text = "正在取消…";
        append_log("已请求取消模型加载", 3);
        set_status("正在取消加载");
        return;
    }
    if (!run.active())
        return;
    runner.cancel();
    run.phase = Phase::Cancelled;
    run.ended_at = RunState::now_seconds();
    append_log("已请求取消，当前采样步结束后停止", 3);
    set_status("已取消");
}

void App::apply_event(const tvlib::Event &event) {
    switch (event.kind) {
    case tvlib::Event::Kind::Log:
        append_log(event.text, log_level(event.level));
        break;
    case tvlib::Event::Kind::Stage:
        apply_stage(event.stage);
        break;
    case tvlib::Event::Kind::Plan:
        // 分段计划：段数 + 预计音频总时长（长文本进度条从此按段/步计算）
        run.chunks = event.chunks;
        run.total_seconds = event.seconds;
        run.progress = std::max(run.progress, kProgressPlan);
        break;
    case tvlib::Event::Kind::Chunk:
        run.chunk = event.chunk;
        if (event.chunks > 0)
            run.chunks = event.chunks;
        run.chunk_seconds = static_cast<float>(event.seconds);
        run.step = 0; // 段内步进归零：ETA 从「整段剩余」重新算，不沿用上一段的 31/31
        run.phase = Phase::Sampling;
        run.progress = std::max(run.progress, sampling_progress(run, 0));
        break;
    case tvlib::Event::Kind::Step:
        run.phase = Phase::Sampling;
        run.step = event.step;
        if (event.total > 0)
            run.steps = event.total;
        if (event.seconds > 0.0) {
            const auto sec = static_cast<float>(event.seconds);
            run.step_seconds = run.step_seconds <= 0.0f ? sec : run.step_seconds * 0.7f + sec * 0.3f;
        }
        run.progress = std::max(run.progress, sampling_progress(run, event.step));
        break;
    case tvlib::Event::Kind::Saved:
        run.out_path = event.text;
        break;
    case tvlib::Event::Kind::Finished:
        finish_run(event.ok, event.cancelled, event.text);
        break;
    case tvlib::Event::Kind::Loaded:
        apply_loaded(event.ok, event.cancelled, event.text);
        break;
    }
}

void App::apply_stage(tvlib::Stage stage) {
    // 预加载阶段：只更新 engine 的进度文案，不影响“生成”状态
    if (engine.loading()) {
        float floor = 0.0f;
        switch (stage) {
        case tvlib::Stage::Loading:
            engine.stage_text = "加载文本 / VAE 模型";
            floor = 0.15f;
            break;
        case tvlib::Stage::Encoding:
            engine.stage_text = "编码参考音";
            floor = 0.60f;
            break;
        case tvlib::Stage::LoadingDit:
            engine.stage_text = "载入 AOT DiT";
            floor = 0.78f;
            break;
        case tvlib::Stage::Idle:
            engine.stage_text = "收尾";
            floor = 0.95f;
            break;
        default:
            engine.stage_text = "准备加载";
            break;
        }
        if (floor > 0.0f)
            engine.progress = std::max(engine.progress, floor);
        return;
    }

    if (run.phase == Phase::Cancelled)
        return;

    // 分段计划已知：进度由「段序号 + 段内步进」驱动（sampling_progress），
    // 阶段只切文案，不再用固定 floor 抢进度（否则第一段解码就把条推到 95%）。
    if (run.chunks > 0 && stage != tvlib::Stage::Saving) {
        switch (stage) {
        case tvlib::Stage::Loading:
            run.phase = Phase::Loading;
            break;
        case tvlib::Stage::Encoding:
            run.phase = Phase::Encoding;
            break;
        case tvlib::Stage::LoadingDit:
            run.phase = Phase::LoadingDit;
            break;
        case tvlib::Stage::Sampling:
            run.phase = Phase::Sampling;
            break;
        case tvlib::Stage::Decoding:
            run.phase = Phase::Decoding;
            break;
        default:
            break; // Done / Failed / Cancelled 统一走 Finished 事件
        }
        return;
    }

    float floor = -1.0f;
    Phase phase = run.phase;
    switch (stage) {
    case tvlib::Stage::Loading:
        phase = Phase::Loading;
        floor = 0.05f;
        break;
    case tvlib::Stage::Encoding:
        phase = Phase::Encoding;
        floor = 0.10f;
        break;
    case tvlib::Stage::LoadingDit:
        phase = Phase::LoadingDit;
        floor = 0.18f;
        break;
    case tvlib::Stage::Sampling:
        phase = Phase::Sampling;
        floor = kProgressPlan;
        break;
    case tvlib::Stage::Decoding:
        phase = Phase::Decoding;
        floor = 0.90f;
        break;
    case tvlib::Stage::Saving:
        phase = Phase::Saving;
        floor = 0.98f;
        break;
    case tvlib::Stage::Done:
    case tvlib::Stage::Failed:
    case tvlib::Stage::Cancelled:
    case tvlib::Stage::Idle:
        return; // 收尾统一走 Finished 事件
    }
    run.phase = phase;
    if (floor >= 0.0f)
        run.progress = std::max(run.progress, floor);
}

void App::finish_run(bool ok, bool cancelled, const std::string &error) {
    run.ended_at = RunState::now_seconds();

    if (cancelled || run.phase == Phase::Cancelled) {
        run.phase = Phase::Cancelled;
        toast("已取消生成");
        return;
    }
    if (ok) {
        run.phase = Phase::Done;
        run.ok = true;
        run.progress = 1.0f;
        rescan_results();
        select_result(run.out_path);
        const ResultItem *r = result();
        toast("生成完成 · " +
              (r ? std::to_string(static_cast<int>(r->seconds + 0.5f)) + " 秒音频" : std::string("已保存")));
        append_log("完成：" + run.out_path, 5);
        return;
    }
    run.phase = Phase::Failed;
    run.error = error.empty() ? "引擎返回错误，请查看运行日志。" : error;
    toast("生成失败：" + run.error);
    append_log("失败：" + run.error, 4);
}

} // namespace voc
