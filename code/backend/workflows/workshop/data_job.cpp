module voc.workflows.workshop.data_job;
import std;
import gsv.training.annotation;
import voc.training.service;

import voc.foundation.text;
import voc.foundation.paths;

extern "C++" {
namespace voc {
// gsv_caption/gsv_format 由 voc.training.service 提供（转调 gsv::i18n），
// 本工作流只依赖训练领域合同与服务接口，不导入 gsv 运行时模块。

std::string review_annotations(const std::string& input, const std::string& output, bool in_place,
                               std::stop_token stop, const gsv::train::AnnotationView& view) {
    namespace fs = std::filesystem;
    const auto source = to_path(input);
    auto target = source;
    if (!in_place) {
        const auto folder = to_path(output);
        const auto base = source.stem().wstring() + L".reviewed";
        const auto extension = source.extension().wstring();
        target = folder / (base + extension);
        for (int suffix = 2; !stop.stop_requested() && fs::exists(target); ++suffix)
            target = folder / (base + L"-" + std::to_wstring(suffix) + extension);
    }
    if (stop.stop_requested()) return {};
    const gsv::train::AnnotationOptions request{.input = source, .output = target, .in_place = in_place};
    return edit_gsv_annotations(request, view) ? wide_to_utf8(fs::absolute(target).wstring()) : std::string{};
}

DataProgress DataJob::snapshot() const {
    std::lock_guard lock(mutex_);
    return status_;
}

// 只交付已完成的产物。消费后由对应控件保存，进度快照不复制路径。
std::string DataJob::take_output() {
    std::lock_guard lock(mutex_);
    if (status_.running) return {};
    return std::exchange(pending_output_, {});
}

DataJob::DataJob() {
    // running/cancelling mirror the Job slot: cleared by the completion signal
    // after Job publishes its terminal state, not by the work items themselves.
    job_.set_completion_signal([this]() noexcept {
        {
            std::lock_guard lock(mutex_);
            status_.running = false;
            status_.cancelling = false;
        }
        if (completed_) completed_();
    });
}

DataJob::~DataJob() = default;

void DataJob::cancel() {
    std::lock_guard lock(mutex_);
    if (!status_.running)
        return;
    status_.cancelling = true;
    job_.cancel();
}

void DataJob::fail(std::string message) {
    std::lock_guard lock(mutex_);
    status_.running = false;
    status_.cancelling = false;
    status_.message = gsv_caption("处理失败");
    status_.last_error = std::move(message);
}

void DataJob::launch(std::function<void(std::stop_token)> work, bool uvr) {
    std::lock_guard lock(mutex_);
    if (status_.running || job_.running())
        return;
    status_ = {.running = true, .uvr = uvr, .message = gsv_caption("正在扫描输入")};
    try {
        const bool started = job_.start([this, work = std::move(work)](tasks::JobContext context) -> std::monostate {
            try {
                if (!work)
                    throw std::runtime_error(gsv_caption("任务失败"));
                work(context.stop);
            } catch (const std::exception &ex) {
                // Record the domain failure but keep running() true until Job
                // publishes the terminal state and the completion signal clears it.
                std::lock_guard status_lock(mutex_);
                status_.message = gsv_caption("处理失败");
                status_.last_error = ex.what();
                throw;
            } catch (...) {
                std::lock_guard status_lock(mutex_);
                status_.message = gsv_caption("处理失败");
                status_.last_error = gsv_caption("任务失败");
                throw;
            }
            return {};
        });
        if (!started) {
            const auto error = job_.snapshot().error;
            status_.running = false;
            status_.cancelling = false;
            status_.message = gsv_caption("处理失败");
            status_.last_error = error.empty() ? gsv_caption("任务失败") : error;
        }
    } catch (const std::exception &ex) {
        status_.running = false;
        status_.cancelling = false;
        status_.message = gsv_caption("处理失败");
        status_.last_error = ex.what();
    } catch (...) {
        status_.running = false;
        status_.cancelling = false;
        status_.message = gsv_caption("处理失败");
        status_.last_error = gsv_caption("任务失败");
    }
}

void DataJob::start(gsv::train::SliceOptions request) {
    launch([this, request = std::move(request)](std::stop_token stop) {
        const auto result =
            gsv::train::run_slice_audio(request, stop, [this](const gsv::train::SliceProgress &event) {
                std::scoped_lock lock(mutex_);
                status_.finished = event.finished;
                status_.total = event.total;
                if (!event.error.empty()) {
                    const auto name = event.file.filename().u8string();
                    status_.last_error = std::string(name.begin(), name.end()) + "  " + event.error;
                }
            });
        std::scoped_lock lock(mutex_);
        status_.message = gsv_format("{} · 成功 {} 个文件 · 输出 {} 段 · 失败 {} 个文件",
                                     result.cancelled ? gsv_caption("已取消") : gsv_caption("切片结束"),
                                     result.files, result.slices, result.failed);
    });
}

void DataJob::start(vocsp::GsvAsrOptions request) {
    launch([this, request = std::move(request)](std::stop_token stop) {
        auto result = vocsp::run_gsv_asr(request, stop, [this](const vocsp::GsvAsrProgress &update) {
            std::scoped_lock lock(mutex_);
            status_.finished = update.finished;
            status_.total = update.total;
            status_.backend = update.backend;
            status_.message =
                !update.file.empty()
                    ? update.file
                    : (!update.note.empty()
                           ? update.note
                           : (update.backend.empty() ? gsv_caption("正在加载模型") : gsv_caption("正在识别")));
            if (!update.error.empty())
                status_.last_error = update.file + "  " + update.error;
            else if (!update.file.empty() && !update.note.empty())
                status_.last_error = update.file + "  " + update.note;
        });
        std::scoped_lock lock(mutex_);
        status_.message = gsv_format(
            "{} · 成功 {} 个文件 · 失败 {} 个文件",
            result.cancelled ? gsv_caption("已取消")
                             : (result.manifest.empty() ? gsv_caption("未生成清单") : gsv_caption("识别完成")),
            result.succeeded, result.failed);
        if (!result.cancelled && !result.manifest.empty())
            pending_output_ = std::move(result.manifest);
    });
}

void DataJob::start(gsv::train::PrepareDatasetOptions request) {
    launch([this, request = std::move(request)](std::stop_token stop) {
        const auto result =
            prepare_gsv_dataset(request, stop, [this](const gsv::train::DatasetProgress &update) {
                std::scoped_lock lock(mutex_);
                status_.finished = update.finished;
                status_.total = update.total;
                status_.message = update.file.empty() ? gsv_caption("正在准备训练数据") : update.file;
                if (!update.error.empty())
                    status_.last_error = gsv_format("清单第 {} 行  {}", update.line, update.error);
            });
        std::scoped_lock lock(mutex_);
        if (result.reused)
            status_.finished = result.succeeded;
        status_.message = gsv_format("{} · 成功 {} 条 · 失败 {} 条",
                                     result.cancelled ? gsv_caption("已取消")
                                     : result.reused  ? gsv_caption("已复用完整数据集")
                                                      : gsv_caption("准备完成"),
                                     result.succeeded, result.failed);
        if (!result.cancelled && !result.output.empty())
            pending_output_ = wide_to_utf8(result.output.wstring());
    });
}

} // namespace voc
}
