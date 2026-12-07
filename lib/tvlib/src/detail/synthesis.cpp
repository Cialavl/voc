#include "detail/synthesis.h"

#include "detail/audio_io.h"
#include "detail/backend.h"
#include "detail/text_norm.h"

#include "support/fsutil.h"
#include "support/text.h"

#include <cstdint>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvlib::detail {
namespace {

using tvlib::Level;
using tvlib::Stage;

// 取消检查统一收在这里：返回 true 表示已请求停止
bool stopped(std::stop_token stop, Result& result) {
    if (!stop.stop_requested()) return false;
    result.cancelled = true;
    result.error = "已取消";
    return true;
}

} // namespace

Result run(Backend& backend, const Request& req, const Events& events, std::stop_token stop) {
    Result result;
    result.out_wav = req.out_wav;

    try {
        if (trim_copy(req.text).empty()) throw std::runtime_error("台词为空");
        if (req.out_wav.empty()) throw std::runtime_error("输出路径为空");

        report(events, Level::Info,
               std::format("=== tvlib 声音克隆（C++ / LibTorch {}）===", torch_version()));
        report(events, Level::Info, "  models     = " + req.models_dir);
        report(events, Level::Info, "  voice      = " + req.voice_dir);
        report(events, Level::Info, "  output     = " + req.out_wav);
        report(events, Level::Info,
               std::format("  steps={}  guidance={:.1f}  method={}", req.steps, req.guidance,
                           req.use_apg ? "apg" : "cfg"));

        const auto script = text::normalize(req.text);
        report(events, Level::Info, "  gen_text    = \"" + script + "\"");

        // 分段规划：每段都装得进「单次生成容量」与 token 预算（超长句在此降级拆分，不丢字）
        const auto plan = backend.plan_text(script, events);
        if (plan.chunks.size() > 1)
            report(events, Level::Info,
                   std::format("  [info] 台词切成 {} 段分别生成（每段裁尾静音后拼接）", plan.chunks.size()));
        if (events.plan) events.plan(static_cast<int>(plan.chunks.size()), plan.total_seconds);

        // 每次生成前复位随机种子：同一台词的输出保持可复现
        backend.prepare_run();

        const GenParams params{req.steps, req.guidance, req.use_apg};
        std::vector<float> audio;
        for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
            if (stopped(stop, result)) {
                report_stage(events, Stage::Cancelled);
                return result;
            }
            const auto& chunk = plan.chunks[i];
            if (events.chunk)
                events.chunk(static_cast<int>(i + 1), static_cast<int>(plan.chunks.size()), chunk.seconds);
            if (plan.chunks.size() > 1)
                report(events, Level::Stage,
                       std::format("--- 第 {}/{} 段（预计 {:.1f}s）---", i + 1, plan.chunks.size(), chunk.seconds));
            const auto segment = backend.generate(chunk.text, params, events, stop);
            audio.insert(audio.end(), segment.begin(), segment.end());
        }

        if (stopped(stop, result)) {
            report_stage(events, Stage::Cancelled);
            return result;
        }
        if (audio.empty())
            throw std::runtime_error("所有分段都被裁剪为空，没有可写入的音频");

        report_stage(events, Stage::Saving);
        ensure_directory(path_parent(req.out_wav));
        audio::write_wav(req.out_wav, audio.data(), static_cast<std::int64_t>(audio.size()),
                         audio::kSampleRate);

        result.ok = true;
        result.seconds = static_cast<double>(audio.size()) / audio::kSampleRate;
        report(events, Level::Success, std::format("[7] 已保存：{}（{:.1f}s）", req.out_wav, result.seconds));
        if (events.saved) events.saved(result.out_wav, result.seconds);
        report_stage(events, Stage::Done);
        report(events, Level::Success, "完成");
    } catch (const std::exception& e) {
        result.ok = false;
        result.error = e.what();
        report(events, Level::Error, std::string("ERROR: ") + result.error);
        report_stage(events, Stage::Failed);
    } catch (...) {
        result.ok = false;
        result.error = "未知异常";
        report(events, Level::Error, "ERROR: 未知异常");
        report_stage(events, Stage::Failed);
    }
    return result;
}

} // namespace tvlib::detail
