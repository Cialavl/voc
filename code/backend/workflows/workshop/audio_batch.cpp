module voc.workflows.workshop.data_job;
import std;
import voc.audio.batch;
import voc.inference.service.enhancement.enhancement;

import voc.training.service;
import voc.foundation.text;

extern "C++" {
namespace voc {
// gsv::train::{UvrOptions,DenoiseOptions,AudioBatchProgress} 来自纯合同 voc.audio.batch；
// gsv_caption/gsv_format 来自 voc.training.service，工作流不直接导入 gsv 运行时模块。

void DataJob::start(bool uvr, gsv::train::UvrOptions uvr_request, gsv::train::DenoiseOptions denoise_request) {
    launch(
        [this, uvr, uvr_request = std::move(uvr_request),
         denoise_request = std::move(denoise_request)](std::stop_token stop) {
            const auto progress = [this](const gsv::train::AudioBatchProgress &event) {
                std::scoped_lock lock(mutex_);
                status_.finished = event.finished;
                status_.total = event.total;
                status_.message = event.file.empty() ? gsv_caption("正在加载模型")
                                                     : wide_to_utf8(event.file.filename().wstring());
                if (!event.error.empty())
                    status_.last_error = status_.message + "  " + event.error;
            };
            const auto result = uvr ? inference::separate(uvr_request, stop, progress)
                                    : inference::denoise(denoise_request, stop, progress);
            std::scoped_lock lock(mutex_);
            status_.message = gsv_format("{} · 成功 {} 个文件 · 输出 {} 轨 · 失败 {} 个文件",
                                         result.cancelled ? gsv_caption("已取消") : gsv_caption("处理结束"),
                                         result.succeeded, result.outputs, result.failed);
        },
        uvr);
}
} // namespace voc
}
