module voc.inference.longcat;
import std;
import voc.inference.longcat.assets;
import voc.inference.longcat.detail;
import voc.tasks.job;

namespace voc::inference::longcat {
namespace {

struct WorkOutcome {
    enum class Kind { Load, Synthesize, Release };
    Kind kind = Kind::Release;
};

bool resolve_device(Device requested, Device& actual, Error& error) {
    switch (requested) {
    case Device::Auto:
    case Device::Cpu:
        actual = Device::Cpu;
        return true;
    case Device::Cuda:
        actual = Device::Cpu;
        error = Error{ErrorKind::DeviceUnavailable,
                      "LongCat 当前仅支持 CPU（随包 DiT 为 CPU AOTI 内核，缺少匹配的 CUDA 产物）"};
        return false;
    }
    actual = Device::Cpu;
    error = Error{ErrorKind::DeviceUnavailable, "未知的 LongCat 设备请求"};
    return false;
}

} // namespace

struct LongCatSession::Impl {
    // 声明顺序即销毁逆序：job 必须最先销毁（取消并 join worker），然后才能释放后端。
    std::unique_ptr<detail::Backend> backend;
    mutable std::mutex mutex;
    std::list<Update> queue;
    bool closed = false;
    bool loaded = false;
    SessionState state = SessionState::Idle;
    Device requested_device = Device::Auto;
    Device actual_device = Device::Cpu;
    std::string models_dir;
    std::string voice_dir;
    std::string encoder;
    std::string backend_name;
    // 已加载资产的同路径内容身份（审查 R15）：解决“路径相同但文件被覆盖/替换”仍复用旧模型的问题。
    assets::AssetStamp models_stamp;
    assets::AssetStamp voice_stamp;
    bool assets_valid = false;
    bool assets_changed = false;
    std::move_only_function<void() noexcept> signal;
    std::list<Update> terminal;
    std::optional<tasks::Job<WorkOutcome>> job;

    Impl() : backend(detail::make_backend()) {
        job.emplace();
        job->set_completion_signal([this]() noexcept {
            std::lock_guard lock(mutex);
            if (!closed) {
                queue.splice(queue.end(), terminal);
                if (signal) signal();
            }
            else terminal.clear();
        });
    }

    void push(Update update) {
        std::lock_guard lock(mutex);
        queue.push_back(std::move(update));
    }

    [[nodiscard]] std::expected<void, Error> submit_load(LoadRequest request) {
        {
            std::lock_guard lock(mutex);
            if (closed) return std::unexpected(Error{ErrorKind::Closed, "会话已关闭"});
        }
        Device actual = Device::Cpu;
        if (Error error; !resolve_device(request.device, actual, error)) return std::unexpected(std::move(error));
        if (job->running()) return std::unexpected(Error{ErrorKind::Busy, "正在加载或生成，请稍候"});

        // 同一路径的模型/参考资产内容变化时，引擎按路径复用会跳过加载，必须显式要求先卸载再重载。
        const auto current_models_stamp = assets::stamp_model_assets(request.models_dir);
        const auto current_voice_stamp = assets::stamp_voice_assets(request.voice_dir);
        {
            std::lock_guard lock(mutex);
            const bool same_targets =
                models_dir == request.models_dir && voice_dir == request.voice_dir && encoder == request.encoder;
            if (assets_valid && same_targets &&
                (this->models_stamp != current_models_stamp || this->voice_stamp != current_voice_stamp))
                request.discard_previous = true;
        }

        SessionState previous_state;
        bool previous_loaded;
        Device previous_requested;
        Device previous_actual;
        {
            std::lock_guard lock(mutex);
            previous_state = state;
            previous_loaded = loaded;
            previous_requested = requested_device;
            previous_actual = actual_device;
            state = SessionState::Loading;
            loaded = false;
            requested_device = request.device;
            actual_device = actual;
        }
        const bool started = job->start([this, request = std::move(request), actual,
                                         current_models_stamp, current_voice_stamp](tasks::JobContext context) mutable {
            LoadRequest req = std::move(request);
            LoadResult result;
            result.execution = ExecutionInfo{req.device, actual, {}};
            try {
                const detail::UpdateSink sink = [this](const Update& update) { push(update); };
                result = backend->load(req, sink, context.stop);
                if (result.outcome == Outcome::Succeeded && context.stop.stop_requested()) {
                    result.outcome = Outcome::Cancelled;
                    result.error = Error{ErrorKind::Cancelled, "已取消"};
                } else if (result.outcome == Outcome::Succeeded &&
                           (current_models_stamp != assets::stamp_model_assets(req.models_dir) ||
                            current_voice_stamp != assets::stamp_voice_assets(req.voice_dir))) {
                    result.outcome = Outcome::Failed;
                    result.error = Error{ErrorKind::ModelMismatch, "加载期间模型或音色已变化，请重新加载"};
                }
                if (result.outcome != Outcome::Succeeded && result.error.kind == ErrorKind::None) {
                    result.error = Error{result.outcome == Outcome::Cancelled ? ErrorKind::Cancelled
                                                                             : ErrorKind::ModelLoadFailed,
                                         result.outcome == Outcome::Cancelled ? std::string("已取消")
                                                                              : std::string("加载失败")};
                }
                // 失败或取消后不允许保留半加载状态（Engine::load 在取消时可能留下 models_match 为真的半初始化后端）。
                if (result.outcome != Outcome::Succeeded) backend->unload();
            } catch (const std::exception& e) {
                backend->unload();
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::ModelLoadFailed, e.what()};
            } catch (...) {
                backend->unload();
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::ModelLoadFailed, "未知异常"};
            }
            {
                std::lock_guard lock(mutex);
                if (!result.execution.backend.empty()) backend_name = result.execution.backend;
                if (result.outcome == Outcome::Succeeded) {
                    state = SessionState::Ready;
                    loaded = true;
                    models_dir = req.models_dir;
                    voice_dir = req.voice_dir;
                    encoder = req.encoder;
                    requested_device = req.device;
                    actual_device = actual;
                    this->models_stamp = current_models_stamp;
                    this->voice_stamp = current_voice_stamp;
                    assets_valid = true;
                    assets_changed = false;
                } else {
                    state = SessionState::Idle;
                    loaded = false;
                    models_dir.clear();
                    voice_dir.clear();
                    encoder.clear();
                    this->models_stamp = {};
                    this->voice_stamp = {};
                    assets_valid = false;
                    assets_changed = false;
                }
                terminal.emplace_back(LoadFinished{std::move(result)});
            }
            return WorkOutcome{WorkOutcome::Kind::Load};
        });
        if (!started) {
            std::lock_guard lock(mutex);
            state = previous_state;
            loaded = previous_loaded;
            requested_device = previous_requested;
            actual_device = previous_actual;
            return std::unexpected(Error{ErrorKind::WorkerStartFailed, "加载线程启动失败"});
        }
        return {};
    }

    [[nodiscard]] std::expected<void, Error> submit_synthesize(SynthesisRequest request) {
        {
            std::lock_guard lock(mutex);
            if (closed) return std::unexpected(Error{ErrorKind::Closed, "会话已关闭"});
        }
        Device actual = Device::Cpu;
        if (Error error; !resolve_device(request.device, actual, error)) return std::unexpected(std::move(error));
        if (job->running()) return std::unexpected(Error{ErrorKind::Busy, "正在生成，请稍候"});
        // 复用前重新采集参考/模型资产身份：路径相同但内容被覆盖时，继续复用会读到旧的参考音编码。
        const auto current_models_stamp = assets::stamp_model_assets(request.models_dir);
        const auto current_voice_stamp = assets::stamp_voice_assets(request.voice_dir);
        {
            std::lock_guard lock(mutex);
            if (!loaded) {
                return std::unexpected(Error{ErrorKind::NotLoaded,
                                              "模型或音色未加载（或与请求不一致），请先调用 Engine::load()"});
            }
            if (models_dir != request.models_dir || voice_dir != request.voice_dir || encoder != request.encoder) {
                return std::unexpected(Error{ErrorKind::ModelMismatch,
                                              "模型或音色未加载（或与请求不一致），请先调用 Engine::load()"});
            }
            if (assets_valid && (this->models_stamp != current_models_stamp || this->voice_stamp != current_voice_stamp)) {
                assets_changed = true;
                return std::unexpected(Error{ErrorKind::ModelMismatch,
                                              "模型或音色文件已在原路径被替换/修改；请重新加载模型（点击「加载模型」）后再生成"});
            }
            assets_changed = false;
            state = SessionState::Synthesizing;
            requested_device = request.device;
            actual_device = actual;
        }
        const bool started = job->start([this, request = std::move(request), actual](tasks::JobContext context) mutable {
            SynthesisRequest req = std::move(request);
            SynthesisResult result;
            result.output_path = req.output_path;
            result.execution = ExecutionInfo{req.device, actual, {}};
            try {
                const detail::UpdateSink sink = [this](const Update& update) { push(update); };
                result = backend->synthesize(req, sink, context.stop);
                if (result.outcome != Outcome::Succeeded && result.error.kind == ErrorKind::None) {
                    result.error = Error{result.outcome == Outcome::Cancelled ? ErrorKind::Cancelled
                                                                             : ErrorKind::SynthesisFailed,
                                         result.outcome == Outcome::Cancelled ? std::string("已取消")
                                                                              : std::string("引擎返回错误，请查看运行日志。")};
                }
            } catch (const std::exception& e) {
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::SynthesisFailed, e.what()};
                result.execution = ExecutionInfo{req.device, actual, {}};
            } catch (...) {
                result.outcome = Outcome::Failed;
                result.error = Error{ErrorKind::SynthesisFailed, "未知异常"};
                result.execution = ExecutionInfo{req.device, actual, {}};
            }
            {
                std::lock_guard lock(mutex);
                if (!result.execution.backend.empty()) backend_name = result.execution.backend;
                state = SessionState::Ready;
                terminal.emplace_back(SynthesisFinished{std::move(result)});
            }
            return WorkOutcome{WorkOutcome::Kind::Synthesize};
        });
        if (!started) {
            std::lock_guard lock(mutex);
            state = SessionState::Ready;
            return std::unexpected(Error{ErrorKind::WorkerStartFailed, "推理线程启动失败"});
        }
        return {};
    }

    [[nodiscard]] std::expected<void, Error> submit_release() {
        {
            std::lock_guard lock(mutex);
            if (closed) return std::unexpected(Error{ErrorKind::Closed, "会话已关闭"});
        }
        if (job->running()) return std::unexpected(Error{ErrorKind::Busy, "正在加载或生成，请稍候"});
        SessionState previous_state;
        {
            std::lock_guard lock(mutex);
            previous_state = state;
            state = SessionState::Releasing;
        }
        const bool started = job->start([this](tasks::JobContext) {
            try {
                backend->unload();
            } catch (...) {
            }
            {
                std::lock_guard lock(mutex);
                state = SessionState::Idle;
                loaded = false;
                models_dir.clear();
                voice_dir.clear();
                encoder.clear();
                models_stamp = {};
                voice_stamp = {};
                assets_valid = false;
                assets_changed = false;
            }
            return WorkOutcome{WorkOutcome::Kind::Release};
        });
        if (!started) {
            std::lock_guard lock(mutex);
            state = previous_state;
            return std::unexpected(Error{ErrorKind::WorkerStartFailed, "释放线程启动失败"});
        }
        return {};
    }

    void close_session() {
        {
            std::lock_guard lock(mutex);
            if (closed) return;
            closed = true;
        }
        if (job) {
            job->cancel();
            job.reset(); // Job::~Job -> Lane::~Lane，取消并 join 工作线程
        }
        try {
            backend->unload();
        } catch (...) {
        }
        std::lock_guard lock(mutex);
        state = SessionState::Idle;
        loaded = false;
        requested_device = Device::Auto;
        actual_device = Device::Cpu;
        models_dir.clear();
        voice_dir.clear();
        encoder.clear();
        backend_name.clear();
        models_stamp = {};
        voice_stamp = {};
        assets_valid = false;
        assets_changed = false;
        queue.clear();
    }
};

LongCatSession::LongCatSession() : impl_(std::make_unique<Impl>()) {}
LongCatSession::~LongCatSession() { close(); }

void LongCatSession::set_completion_signal(std::move_only_function<void() noexcept> signal) {
    std::lock_guard lock(impl_->mutex);
    impl_->signal = std::move(signal);
}


std::expected<void, Error> LongCatSession::load(LoadRequest request) {
    return impl_->submit_load(std::move(request));
}

std::expected<void, Error> LongCatSession::synthesize(SynthesisRequest request) {
    return impl_->submit_synthesize(std::move(request));
}

std::expected<void, Error> LongCatSession::release() { return impl_->submit_release(); }

void LongCatSession::cancel() {
    if (impl_ && impl_->job) impl_->job->cancel();
}

std::vector<Update> LongCatSession::drain() {
    std::vector<Update> out;
    std::lock_guard lock(impl_->mutex);
    out.assign(std::make_move_iterator(impl_->queue.begin()), std::make_move_iterator(impl_->queue.end()));
    impl_->queue.clear();
    return out;
}

bool LongCatSession::busy() const { return impl_ && impl_->job && impl_->job->running(); }

SessionSnapshot LongCatSession::snapshot() const {
    SessionSnapshot snapshot;
    std::lock_guard lock(impl_->mutex);
    snapshot.state = impl_->state;
    snapshot.busy = impl_->job && impl_->job->running();
    snapshot.loaded = impl_->loaded;
    snapshot.assets_changed = impl_->assets_changed;
    snapshot.requested_device = impl_->requested_device;
    snapshot.actual_device = impl_->actual_device;
    snapshot.backend = impl_->backend_name;
    snapshot.models_dir = impl_->models_dir;
    snapshot.voice_dir = impl_->voice_dir;
    snapshot.encoder = impl_->encoder;
    return snapshot;
}

void LongCatSession::close() {
    if (impl_) impl_->close_session();
}

} // namespace voc::inference::longcat
