#include "tvlib/engine.h"

#include "detail/backend.h"
#include "detail/synthesis.h"

#include "support/fsutil.h"

#include <exception>
#include <string>
#include <utility>

namespace tvlib {
namespace {

Status failed_status(const Events& events, std::string message) {
    Status status;
    status.ok = false;
    status.error = std::move(message);
    detail::report(events, Level::Error, std::string("ERROR: ") + status.error);
    detail::report_stage(events, Stage::Failed);
    return status;
}

Result failed_result(const Events& events, std::string message) {
    Result result;
    result.ok = false;
    result.error = std::move(message);
    detail::report(events, Level::Error, std::string("ERROR: ") + result.error);
    detail::report_stage(events, Stage::Failed);
    return result;
}

} // namespace

struct Engine::Impl {
    std::unique_ptr<detail::Backend> backend;
    std::string models_dir;
    std::string encoder = "vae_encoder.pt";
    std::string voice_dir;
    bool voice_ready = false;

    bool models_match(const std::string& models, const std::string& enc) const {
        return backend != nullptr && models_dir == models && encoder == enc;
    }
    bool voice_match(const std::string& voice) const { return voice_ready && voice_dir == voice; }

    void drop() {
        backend.reset();
        models_dir.clear();
        encoder = "vae_encoder.pt";
        voice_dir.clear();
        voice_ready = false;
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Status Engine::load(const std::string& models_dir, const std::string& voice_dir, const Events& events,
                    std::stop_token stop, const std::string& encoder) {
    Status status;
    try {
        if (!detail::is_directory(models_dir))
            throw std::runtime_error("模型目录不存在：" + models_dir);
        if (!detail::is_directory(voice_dir))
            throw std::runtime_error("音色目录不存在：" + voice_dir);

        // —— 模型：只在 models_dir / encoder 变化时重载 ——
        if (!impl_->models_match(models_dir, encoder)) {
            impl_->drop();   // 先丢掉旧的，避免两份权重同时驻留
            auto backend = detail::make_backend();
            backend->load_models(models_dir, encoder, events, stop);
            impl_->backend = std::move(backend);
            impl_->models_dir = models_dir;
            impl_->encoder = encoder;
        }
        if (stop.stop_requested()) {
            status.cancelled = true;
            status.error = "已取消";
            detail::report_stage(events, Stage::Cancelled);
            return status;
        }

        // —— 音色：只在 voice_dir 变化时重新编码参考音 ——
        if (!impl_->voice_match(voice_dir)) {
            impl_->backend->load_voice(voice_dir, events, stop);
            impl_->voice_dir = voice_dir;
            impl_->voice_ready = true;
        }
        if (stop.stop_requested()) {
            status.cancelled = true;
            status.error = "已取消";
            detail::report_stage(events, Stage::Cancelled);
            return status;
        }

        status.ok = true;
        detail::report_stage(events, Stage::Idle);
    } catch (const std::exception& e) {
        impl_->drop();   // 半加载状态不可用，整体回退
        return failed_status(events, e.what());
    } catch (...) {
        impl_->drop();
        return failed_status(events, "未知异常");
    }
    return status;
}

Result Engine::generate(const Request& req, const Events& events, std::stop_token stop) {
    if (!impl_->models_match(req.models_dir, req.encoder) || !impl_->voice_match(req.voice_dir))
        return failed_result(events, "模型或音色未加载（或与请求不一致），请先调用 Engine::load()");
    return detail::run(*impl_->backend, req, events, stop);
}

Result Engine::synthesize(const Request& req, const Events& events, std::stop_token stop) {
    if (!impl_->models_match(req.models_dir, req.encoder) || !impl_->voice_match(req.voice_dir)) {
        const auto status = load(req.models_dir, req.voice_dir, events, stop, req.encoder);
        if (!status.ok) {
            Result result;
            result.ok = false;
            result.cancelled = status.cancelled;
            result.error = status.error;
            return result;
        }
    }
    return detail::run(*impl_->backend, req, events, stop);
}

void Engine::unload() { impl_->drop(); }

bool Engine::loaded() const { return impl_->backend != nullptr; }

bool Engine::has_voice() const { return impl_->voice_ready; }

bool Engine::matches(const Request& req) const {
    return impl_->models_match(req.models_dir, req.encoder) && impl_->voice_match(req.voice_dir);
}

std::string Engine::models_dir() const { return impl_->models_dir; }

std::string Engine::voice_dir() const { return impl_->voice_dir; }

} // namespace tvlib
