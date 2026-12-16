#include <cmath>
import std;
import voc.workflows.longcat;
import voc.inference.longcat;
import voc.workflows.synthesis.longcat.plan;

import voc.foundation.paths;
import voc.foundation.text;

namespace voc {

namespace lc = inference::longcat;

namespace {
// 日志级别与 LogLine::level 一一对应（0 普通 … 5 成功）
int log_level(lc::LogLevel level) {
    switch (level) {
    case lc::LogLevel::Info:
        return 0;
    case lc::LogLevel::Stage:
        return 1;
    case lc::LogLevel::Step:
        return 2;
    case lc::LogLevel::Warning:
        return 3;
    case lc::LogLevel::Error:
        return 4;
    case lc::LogLevel::Success:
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
LongCat::LongCat(WorkspaceSettings& prefs, VoiceCatalog& catalog, OutputHistory& output, const FactoryState& batch)
    : settings(prefs), voices(catalog), history(output), factory(batch) {
    voices.can_select_voice = [this] { return can_select_voice(); };
    voices.on_selection = [this](bool reload) { voice_changed(reload); };
}

LongCat::~LongCat() {
    voices.can_select_voice = {};
    voices.on_selection = {};
    runner.close();
}

void LongCat::voice_changed(bool reload) {
    const auto* selected = voices.voice();
    if (!selected) { invalidate_engine("音色库已变化"); return; }
    out_name = suggested_out_name();
    if ((engine.ready() || engine.loading()) && engine.voice_dir != selected->dir) {
        if (reload && engine.ready() && can_load() && reload_engine()) return;
        invalidate_engine("音色已切换");
    } else settings.feedback.set_status("已选音色 · " + selected->name);
}

void LongCat::import_script(const std::string& path) {
    if (path.empty()) return;
    script_job_.submit([path, original = settings.cfg.script](std::stop_token) {
        if (!path_exists(path) || is_directory(path)) throw std::runtime_error("无法打开台词文件");
        return ScriptImport{path_filename(path), original, read_text_file(path)};
    });
}

void LongCat::poll() {
    if (auto update = script_job_.poll()) {
        if (auto& file = update->first; file && settings.cfg.script == file->original) {
            settings.cfg.script = std::move(file->text);
            settings.feedback.toast("已载入台词：" + file->filename);
        } else if (update->second) settings.feedback.toast("读取台词文件失败");
        else settings.feedback.toast("台词已被编辑，保留当前内容");
    }
    for (const auto& update : runner.drain()) apply_update(update);
    if (invalidate_pending_ && !runner.busy()) flush_invalidate();
}

bool LongCat::engine_ready() const { return settings.models.longcat.ready && settings.models.longcat.dir == settings.cfg.models_dir; }

std::string LongCat::model_summary() const {
    const auto &model = settings.models.longcat;
    if (model.package.empty())
        return path_filename(settings.cfg.models_dir);
    return std::format("{} · LT={} TL={}", model.package, model.lt, model.tl);
}

bool LongCat::engine_loaded_current() const {
    if (!engine.ready())
        return false;
    const VoiceProfile *v = voices.voice();
    return engine.models_dir == settings.cfg.models_dir && engine.encoder == AppConfig::encoder_file(settings.cfg.encoder) &&
           engine.voice_dir == (v ? v->dir : std::string()) && !runner.snapshot().assets_changed;
}

bool LongCat::can_load() const {
    return !runner.busy() && !factory.active() && engine_ready() && voices.voice() && voices.voice()->can_synthesize();
}

bool LongCat::can_unload() const {
    // 只卸载「已就绪 + 引擎空闲」的模型：加载中/生成中由服务会话持有引擎，join 会卡 UI
    return engine.ready() && !runner.busy() && !factory.active();
}

bool LongCat::unload_engine() {
    if (!can_unload()) {
        // 不可卸载的三种原因：未加载 / 加载或生成中 / 音色工厂占用
        if (!engine.ready())
            settings.feedback.toast("模型尚未加载，无需卸载");
        else if (runner.busy())
            settings.feedback.toast("正在加载或生成，请稍候再卸载模型");
        else
            settings.feedback.toast("音色工厂运行中，结束后再卸载模型");
        return false;
    }
    if (!runner.release())
        return false;
    engine = EngineState{};
    settings.feedback.toast("正在释放模型内存");
    return true;
}

bool LongCat::load_engine(bool discard_previous) {
    if (runner.busy()) {
        settings.feedback.toast("正在加载或生成，请稍候");
        return false;
    }
    if (factory.active()) {
        settings.feedback.toast("音色工厂运行中，等它结束再加载模型");
        return false;
    }
    if (!engine_ready()) {
        settings.feedback.toast("找不到模型：" + settings.cfg.models_dir);
        return false;
    }
    const VoiceProfile *v = voices.voice();
    if (!v || !v->can_synthesize()) {
        settings.feedback.toast(v ? "音色不可用：" + v->synthesize_hint() : std::string("请先选择一个可合成音色（需 profile.pt + 非空 source.txt）"));
        return false;
    }
    // 编码器文件缺失时回退默认
    if (settings.cfg.encoder == 1 && !path_exists(path_join(settings.cfg.models_dir, AppConfig::encoder_file(1)))) {
        settings.cfg.encoder = 0;
        settings.log.append_log("提示：未找到 vae_encoder_mean.pt，已改用默认编码器 vae_encoder.pt", 3);
    }

    lc::LoadRequest req;
    req.models_dir = settings.cfg.models_dir;
    req.voice_dir = v->dir;
    req.encoder = AppConfig::encoder_file(settings.cfg.encoder);
    req.device = lc::Device::Auto;
    req.discard_previous = discard_previous;

    engine = EngineState{};
    engine.state = EngineState::State::Loading;
    engine.started_at = RunState::now_seconds();
    engine.progress = 0.02f;
    engine.stage_text = "准备加载";
    settings.refresh_models();
    settings.log.append_log("--- 加载模型 ---", 1);
    settings.log.append_log("模型：" + model_summary(), 0);
    settings.log.append_log("音色：" + v->name, 0);

    if (auto accepted = runner.load(std::move(req)); !accepted) {
        engine.state = EngineState::State::Failed;
        engine.error = accepted.error().message.empty() ? "加载线程启动失败" : accepted.error().message;
        engine.stage_text = "加载失败";
        settings.feedback.toast(engine.error);
        return false;
    }
    settings.feedback.set_status("正在加载模型 · " + v->name);
    return true;
}

bool LongCat::reload_engine() {
    if (runner.busy()) {
        settings.feedback.toast("正在加载或生成，请稍候");
        return false;
    }
    return load_engine(true);
}

void LongCat::invalidate_engine(std::string reason) {
    if (engine.state == EngineState::State::Idle && !invalidate_pending_)
        return;
    invalidate_pending_ = true;
    invalidate_reason_ = std::move(reason);
    if (runner.busy()) {
        runner.cancel();
        settings.log.append_log("模型状态已变化（" + invalidate_reason_ + "），正在停止当前任务…", 3);
        settings.feedback.set_status("模型状态已变化，正在停止…");
    } else {
        flush_invalidate();
    }
}

void LongCat::flush_invalidate() {
    if (!runner.release())
        return;
    invalidate_pending_ = false;
    engine = EngineState{};
    settings.log.append_log("模型已卸载：" + invalidate_reason_ + "；请重新点击「加载模型」", 1);
    settings.feedback.set_status("模型需重新加载：" + invalidate_reason_);
}

void LongCat::apply_loaded(bool ok, bool cancelled, const std::string &error) {
    engine.done_at = RunState::now_seconds();

    if (ok) {
        const VoiceProfile *v = voices.voice();
        engine.state = EngineState::State::Ready;
        engine.progress = 1.0f;
        engine.stage_text = "已就绪";
        engine.models_dir = settings.cfg.models_dir;
        engine.voice_dir = v ? v->dir : std::string();
        engine.encoder = AppConfig::encoder_file(settings.cfg.encoder);
        engine.error.clear();
        settings.refresh_models();
        settings.log.append_log("模型已就绪 · " + model_summary(), 5);
        settings.feedback.toast("模型已就绪，可以开始生成");
        settings.feedback.set_status("模型已就绪 · " + (v ? v->name : std::string("已加载")));
        return;
    }

    engine.progress = 0.0f;
    if (cancelled) {
        engine.state = EngineState::State::Idle;
        engine.stage_text = "已取消";
        settings.log.append_log("模型加载已取消", 3);
        settings.feedback.set_status("模型加载已取消");
        return;
    }
    if (invalidate_pending_) {
        flush_invalidate();
        return;
    }
    engine.state = EngineState::State::Failed;
    engine.error = error.empty() ? "加载失败" : error;
    engine.stage_text = "加载失败";
    settings.log.append_log("模型加载失败：" + engine.error, 4);
    settings.feedback.toast("模型加载失败：" + engine.error);
    settings.feedback.set_status("模型加载失败");
}

std::string LongCat::text_trimmed() const {
    const std::string raw = settings.cfg.script;
    return trim_copy(raw);
}

float LongCat::estimate_seconds(const std::string &text) const {
    return static_cast<float>(lc::estimate_seconds(text));
}

// 不加载模型时的粗略段数：按模型包尺寸 + 「参考音最多 88 帧（7.5s）」估算单段容量。
// 实际段数以生成开始时的 plan 事件为准（那个用真实参考音帧数与分词器算）。
int LongCat::estimate_chunks(const std::string &text) const {
    // 纯规则保存在无推理依赖的 voc.workflows.synthesis.longcat.plan 中，可直接 CLI 测试。
    return workflows::longcat::estimate_chunks(text, settings.models.longcat.lt);
}

double LongCat::eta_seconds() const {
    return workflows::longcat::eta_seconds({run.phase, run.step, run.steps, run.chunk, run.chunks, run.step_seconds});
}

std::string LongCat::suggested_out_name() const {
    const VoiceProfile *v = voices.voice();
    std::string base = v ? v->name : std::string("output");
    const auto stamp = format_stamp(std::time(nullptr), "%H%M%S");
    return base + "_" + stamp + ".wav";
}

bool LongCat::can_run() const {
    return !run.active() && !engine.loading() && engine.ready() && engine_loaded_current() &&
           !text_trimmed().empty() && voices.voice() && voices.voice()->can_synthesize() && engine_ready();
}

bool LongCat::start_run() {
    if (run.active())
        return false;
    if (engine.loading()) {
        settings.feedback.toast("模型正在加载，请稍候");
        return false;
    }
    if (!engine.ready()) {
        settings.feedback.toast("请先点击「加载模型」");
        return false;
    }
    if (!engine_loaded_current()) {
        invalidate_engine("模型 / 音色 / 编码器已变化");
        settings.feedback.toast("模型 / 音色 / 编码器已变化，请重新加载模型");
        return false;
    }
    const std::string text = text_trimmed();
    if (text.empty()) {
        settings.feedback.toast("台词为空，写点什么再生成吧");
        return false;
    }
    const VoiceProfile *v = voices.voice();
    if (!v || !v->can_synthesize()) {
        settings.feedback.toast(v ? "音色不可用：" + v->synthesize_hint()
                : std::string("请选择一个可合成音色（需 profile.pt 与非空 source.txt）"));
        return false;
    }
    if (!engine_ready()) {
        settings.feedback.toast("找不到模型：" + settings.cfg.models_dir);
        return false;
    }
    const std::string longcat_dir = path_join(settings.cfg.output_dir, "longcat");
    ensure_directory(longcat_dir);

    std::string name = trim_copy(out_name);
    if (name.empty())
        name = suggested_out_name();
    if (path_extension(name) != ".wav")
        name += ".wav";
    const std::string out_path = path_join(longcat_dir, name);

    // 保险：编码器文件缺失时回退默认（start_run 之前用户可能删掉过文件）
    if (settings.cfg.encoder == 1 && !path_exists(path_join(settings.cfg.models_dir, AppConfig::encoder_file(1)))) {
        settings.cfg.encoder = 0;
        settings.feedback.toast("未找到 vae_encoder_mean.pt，已改用默认编码器");
    }

    lc::SynthesisRequest req;
    req.models_dir = settings.cfg.models_dir;
    req.voice_dir = v->dir;
    req.text = text;
    req.output_path = out_path;
    req.encoder = AppConfig::encoder_file(settings.cfg.encoder);
    req.steps = settings.cfg.steps;
    req.guidance = settings.cfg.guidance;
    req.use_apg = settings.cfg.method == 0;
    req.device = lc::Device::Auto;

    run = RunState{};
    run.phase = Phase::Starting;
    run.started_at = RunState::now_seconds();
    run.progress = 0.02f;
    run.steps = settings.cfg.steps;
    run.out_path = out_path;
    settings.log.append_log("--- 开始生成 ---", 1);
    settings.log.append_log("音色：" + v->name, 1);
    settings.log.append_log("步数 " + std::to_string(req.steps) + " · 引导 " + std::to_string(req.guidance) + " · " +
                   AppConfig::method_label(settings.cfg.method),
               1);
    settings.log.append_log("输出：" + out_path, 0);

    if (auto accepted = runner.synthesize(std::move(req)); !accepted) {
        run.phase = Phase::Failed;
        run.error = accepted.error().message.empty() ? "推理线程启动失败" : accepted.error().message;
        settings.feedback.toast(run.error);
        return false;
    }
    settings.save_settings();
    settings.feedback.set_status("生成中 · " + v->name);
    return true;
}

void LongCat::cancel_run() {
    if (engine.loading()) {
        runner.cancel();
        engine.stage_text = "正在取消…";
        settings.log.append_log("已请求取消模型加载", 3);
        settings.feedback.set_status("正在取消加载");
        return;
    }
    if (!run.active())
        return;
    runner.cancel();
    run.phase = Phase::Cancelled;
    run.ended_at = RunState::now_seconds();
    settings.log.append_log("已请求取消，当前采样步结束后停止", 3);
    settings.feedback.set_status("已取消");
}

void LongCat::apply_update(const lc::Update &update) {
    std::visit([this](const auto &item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, lc::LogEntry>) {
            settings.log.append_log(item.text, log_level(item.level));
        } else if constexpr (std::is_same_v<T, lc::StageChanged>) {
            apply_stage(item.stage);
        } else if constexpr (std::is_same_v<T, lc::PlanReady>) {
            // 分段计划：段数 + 预计音频总时长（长文本进度条从此按段/步计算）
            run.chunks = item.chunks;
            run.total_seconds = item.total_seconds;
            run.progress = std::max(run.progress, workflows::longcat::kProgressPlan);
        } else if constexpr (std::is_same_v<T, lc::ChunkStarted>) {
            run.chunk = item.index;
            if (item.total > 0)
                run.chunks = item.total;
            run.chunk_seconds = static_cast<float>(item.seconds);
            run.step = 0; // 段内步进归零：ETA 从「整段剩余」重新算，不沿用上一段的 31/31
            run.phase = Phase::Sampling;
            run.progress = std::max(run.progress, workflows::longcat::sampling_progress(run.chunk, run.chunks, 0, run.steps));
        } else if constexpr (std::is_same_v<T, lc::StepCompleted>) {
            run.phase = Phase::Sampling;
            run.step = item.step;
            if (item.total > 0)
                run.steps = item.total;
            if (item.seconds > 0.0) {
                const auto sec = static_cast<float>(item.seconds);
                run.step_seconds = run.step_seconds <= 0.0f ? sec : run.step_seconds * 0.7f + sec * 0.3f;
            }
            run.progress = std::max(run.progress, workflows::longcat::sampling_progress(run.chunk, run.chunks, item.step, run.steps));
        } else if constexpr (std::is_same_v<T, lc::SavedFile>) {
            run.out_path = item.path;
        } else if constexpr (std::is_same_v<T, lc::SynthesisFinished>) {
            const bool ok = item.result.outcome == lc::Outcome::Succeeded;
            const bool cancelled = item.result.outcome == lc::Outcome::Cancelled;
            finish_run(ok, cancelled, item.result.error.message);
        } else if constexpr (std::is_same_v<T, lc::LoadFinished>) {
            const bool ok = item.result.outcome == lc::Outcome::Succeeded;
            const bool cancelled = item.result.outcome == lc::Outcome::Cancelled;
            apply_loaded(ok, cancelled, item.result.error.message);
        }
    }, update);
}

void LongCat::apply_stage(lc::Stage stage) {
    // 预加载阶段：只更新 engine 的进度文案，不影响“生成”状态
    if (engine.loading()) {
        float floor = 0.0f;
        switch (stage) {
        case lc::Stage::Loading:
            engine.stage_text = "加载文本 / VAE 模型";
            floor = 0.15f;
            break;
        case lc::Stage::Encoding:
            engine.stage_text = "编码参考音";
            floor = 0.60f;
            break;
        case lc::Stage::LoadingDit:
            engine.stage_text = "载入 AOT DiT";
            floor = 0.78f;
            break;
        case lc::Stage::Idle:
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
    if (run.chunks > 0 && stage != lc::Stage::Saving) {
        switch (stage) {
        case lc::Stage::Loading:
            run.phase = Phase::Loading;
            break;
        case lc::Stage::Encoding:
            run.phase = Phase::Encoding;
            break;
        case lc::Stage::LoadingDit:
            run.phase = Phase::LoadingDit;
            break;
        case lc::Stage::Sampling:
            run.phase = Phase::Sampling;
            break;
        case lc::Stage::Decoding:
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
    case lc::Stage::Loading:
        phase = Phase::Loading;
        floor = 0.05f;
        break;
    case lc::Stage::Encoding:
        phase = Phase::Encoding;
        floor = 0.10f;
        break;
    case lc::Stage::LoadingDit:
        phase = Phase::LoadingDit;
        floor = 0.18f;
        break;
    case lc::Stage::Sampling:
        phase = Phase::Sampling;
        floor = workflows::longcat::kProgressPlan;
        break;
    case lc::Stage::Decoding:
        phase = Phase::Decoding;
        floor = 0.90f;
        break;
    case lc::Stage::Saving:
        phase = Phase::Saving;
        floor = 0.98f;
        break;
    case lc::Stage::Done:
    case lc::Stage::Failed:
    case lc::Stage::Cancelled:
    case lc::Stage::Idle:
        return; // 收尾统一走 Finished 事件
    }
    run.phase = phase;
    if (floor >= 0.0f)
        run.progress = std::max(run.progress, floor);
}

void LongCat::finish_run(bool ok, bool cancelled, const std::string &error) {
    run.ended_at = RunState::now_seconds();

    if (cancelled || run.phase == Phase::Cancelled) {
        run.phase = Phase::Cancelled;
        settings.feedback.toast("已取消生成");
        return;
    }
    if (ok) {
        run.phase = Phase::Done;
        run.ok = true;
        run.progress = 1.0f;
        history.rescan_results();
        history.select_result(run.out_path);
        const ResultItem *r = history.result();
        settings.feedback.toast("生成完成 · " +
              (r ? std::to_string(static_cast<int>(r->seconds + 0.5f)) + " 秒音频" : std::string("已保存")));
        settings.log.append_log("完成：" + run.out_path, 5);
        return;
    }
    run.phase = Phase::Failed;
    run.error = error.empty() ? "引擎返回错误，请查看运行日志。" : error;
    settings.feedback.toast("生成失败：" + run.error);
    settings.log.append_log("失败：" + run.error, 4);
}

} // namespace voc
