module voc.workflows.workshop.data_job;
import std;
import gsv;
import voc.training.service;

import voc.foundation.text;

extern "C++" {
namespace voc {
using gsv::i18n::gsv_caption;
using gsv::i18n::gsv_format;

DataProgress DataJob::snapshot() const {
    std::lock_guard lock(mutex_);
    return status_;
}

void DataJob::cancel() {
    std::lock_guard lock(mutex_);
    if (!status_.running)
        return;
    status_.cancelling = true;
    lane_.cancel();
}

void DataJob::fail(std::string message) {
    std::lock_guard lock(mutex_);
    status_.running = false;
    status_.message = gsv_caption("处理失败");
    status_.last_error = std::move(message);
}

void DataJob::launch(std::function<void(std::stop_token)> work, bool uvr) {
    {
        std::lock_guard lock(mutex_);
        if (status_.running)
            return;
        auto previous = std::move(status_);
        status_ = {.running = true,
                   .uvr = uvr,
                   .message = gsv_caption("正在扫描输入"),
                   .manifest = std::move(previous.manifest),
                   .dataset = std::move(previous.dataset)};
    }
    try {
        lane_.submit([this, work = std::move(work)](std::stop_token token) {
            try {
                work(token);
            } catch (const std::exception &ex) {
                fail(ex.what());
            } catch (...) {
                fail(gsv_caption("任务失败"));
            }
        });
    } catch (const std::exception &ex) {
        fail(ex.what());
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
        status_.running = false;
        status_.message = gsv_format("{} · 成功 {} 个文件 · 输出 {} 段 · 失败 {} 个文件",
                                     result.cancelled ? gsv_caption("已取消") : gsv_caption("切片结束"),
                                     result.files, result.slices, result.failed);
    });
}

void DataJob::start(vocsp::GsvAsrOptions request) {
    launch([this, request = std::move(request)](std::stop_token stop) {
        const auto result = vocsp::run_gsv_asr(request, stop, [this](const vocsp::GsvAsrProgress &update) {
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
        status_.running = false;
        status_.message = gsv_format(
            "{} · 成功 {} 个文件 · 失败 {} 个文件",
            result.cancelled ? gsv_caption("已取消")
                             : (result.manifest.empty() ? gsv_caption("未生成清单") : gsv_caption("识别完成")),
            result.succeeded, result.failed);
        if (!result.manifest.empty())
            status_.manifest = result.manifest;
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
        status_.running = false;
        if (result.reused)
            status_.finished = result.succeeded;
        status_.message = gsv_format("{} · 成功 {} 条 · 失败 {} 条",
                                     result.cancelled ? gsv_caption("已取消")
                                     : result.reused  ? gsv_caption("已复用完整数据集")
                                                      : gsv_caption("准备完成"),
                                     result.succeeded, result.failed);
        if (!result.output.empty())
            status_.dataset = wide_to_utf8(result.output.wstring());
    });
}

} // namespace voc
}
