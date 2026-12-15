import std;
import voc.workflows.enhancement.separation_job;

import voc.inference.separation;
import voc.foundation.paths;
import voc.foundation.text;

namespace voc {
namespace {

// R16：路径稳定标识——UTF-8 → 宽字符路径，弱规范化 + 词法规范化，Windows 下小写折叠。
// 只用于身份比较，不读取文件内容；路径不存在时 weakly_canonical 退化到绝对化结果。
std::string identity_path(std::string_view path) {
    if (path.empty()) return {};
    auto native = to_path(path);
    std::error_code error;
    auto full = std::filesystem::weakly_canonical(native, error);
    if (error || full.empty()) full = std::filesystem::absolute(native, error).lexically_normal();
    std::wstring text = full.generic_wstring();
#ifdef _WIN32
    for (auto& ch : text)
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
#endif
    return wide_to_utf8(text);
}

std::string join_keys(std::vector<std::string> keys) {
    std::ranges::sort(keys);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::string out;
    for (const auto& key : keys) {
        if (!out.empty()) out += '|';
        out += key;
    }
    return out;
}

} // namespace

SeparationTaskIdentity separation_task_identity(const SeparationRequest& request) {
    SeparationTaskIdentity identity;
    std::vector<std::string> inputs;
    if (!request.input.empty()) inputs.push_back(identity_path(request.input));
    for (const auto& item : request.inputs) {
        const auto key = identity_path(item);
        if (!key.empty()) inputs.push_back(key);
    }
    identity.input_key = join_keys(std::move(inputs));
    if (!request.preset_id.empty()) {
        identity.model_key = "preset:" + request.preset_id + "|" + identity_path(request.models);
    } else if (!request.weights.empty()) {
        identity.model_key = identity_path(request.weights) + "|" + identity_path(request.config);
    }
    // 展示用来源：输入数量/名称 + 模型预设或权重文件名（界面不解析日志，也不猜任务来源）。
    std::string input_label = path_filename(request.input);
    if (input_label.empty() && !request.inputs.empty()) input_label = path_filename(request.inputs.front());
    const std::size_t input_count = request.inputs.size() + (request.input.empty() ? 0 : 1);
    if (input_count > 1) input_label = std::format("{} 个文件", input_count);
    const std::string model_label = !request.preset_id.empty() ? request.preset_id
        : !request.weights.empty() ? path_filename(request.weights) : std::string();
    identity.source = input_label.empty() ? model_label
        : model_label.empty() ? input_label
        : input_label + " · " + model_label;
    return identity;
}

bool separation_status_matches(const SeparationStatus& status, const SeparationTaskIdentity& identity) {
    return status.generation != 0 && status.generation == identity.generation &&
        status.input_set == identity.input_key && status.model_identity == identity.model_key;
}

SeparationJob::SeparationJob() {
    // running mirrors the Job slot: cleared by the completion signal after Job
    // publishes its terminal state.
    job_.set_completion_signal([this]() noexcept {
        std::lock_guard lock(mutex_);
        status_.running = false;
    });
}

SeparationJob::~SeparationJob() = default;

SeparationResult run_separation(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress) {
    return inference::separate(request, stop, progress);
}

std::span<const SeparationPreset> SeparationJob::presets() {
    return inference::separation_model_presets();
}

void SeparationJob::start(SeparationRequest request) {
    if ((request.input.empty() && request.inputs.empty()) || request.primary.empty() ||
        (request.preset_id.empty() ? request.weights.empty() : request.models.empty())) return;

    // 身份在提交前计算：状态始终携带「这次请求」的代次与身份，界面可据此匹配当前选择。
    auto identity = separation_task_identity(request);

    const std::lock_guard lock(mutex_);
    if (status_.running || job_.running()) return;
    status_ = {.running = true, .message = "准备分离"};
    status_.generation = ++generation_;
    identity.generation = status_.generation;
    status_.input_set = identity.input_key;
    status_.model_identity = identity.model_key;
    status_.source = identity.source;
    status_.outputs = 0;
    bool started = false;
    try {
        started = job_.start([this, request = std::move(request)]
                              (tasks::JobContext context) -> std::monostate {
            const std::stop_token stop = context.stop;
            // Record the terminal domain message/error but leave running() to the
            // Job completion signal, so the slot and snapshot turn idle together.
            auto finish = [this](std::string message, std::string error = {}) {
                const std::lock_guard update(mutex_);
                status_.message = std::move(message);
                if (!error.empty()) status_.error = std::move(error);
            };
            try {
                if (stop.stop_requested()) {
                    finish("已取消");
                    return {};
                }
                const auto result = run_separation(request, stop, [this](SeparationProgress event) {
                    const std::lock_guard update(mutex_);
                    if (event.total > 0) {
                        status_.progress = std::clamp((static_cast<float>(event.processed) + event.file_fraction) /
                            static_cast<float>(event.total), 0.0f, 1.0f);
                    }
                    if (event.error) status_.error = std::move(event.message);
                    else if (!event.message.empty()) status_.message = std::move(event.message);
                });
                {
                    const std::lock_guard update(mutex_);
                    status_.outputs = static_cast<int>(result.completed);
                }
                finish(std::format("{} · 成功 {} / {} · 失败 {}",
                    result.cancelled ? "已取消" : "已完成", result.completed, result.total, result.failed));
                return {};
            } catch (const std::exception& error) {
                if (stop.stop_requested()) {
                    finish("已取消");
                    return {};
                }
                finish("分离失败", error.what());
                throw;
            } catch (...) {
                finish("分离失败", "未知错误");
                throw;
            }
        });
    } catch (...) {
        started = false;
    }
    if (!started) {
        const auto error = job_.snapshot().error;
        status_.running = false;
        status_.message = "分离失败";
        status_.error = error.empty() ? "未知错误" : error;
    }
}

void SeparationJob::cancel() {
    std::lock_guard lock(mutex_);
    if (!status_.running) return;
    job_.cancel();
}

SeparationStatus SeparationJob::snapshot() const {
    const std::lock_guard lock(mutex_);
    return status_;
}

} // namespace voc
