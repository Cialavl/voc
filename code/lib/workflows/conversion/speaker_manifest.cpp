#include "lib/workflows/conversion/speaker_manifest.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"
#include "rvc/train/multispeaker.hpp"

#include <charconv>
#include <format>

namespace voc {
namespace {

std::int64_t number(std::string_view value) {
    if (value.empty()) return -2;
    std::int64_t result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end ? result : -2;
}

SpeakerManifestUpdate load_manifest(const std::string& path, std::stop_token stop) {
    if (stop.stop_requested() || !path_exists(path)) return {};
    const auto manifest = rvc::train::read_multispeaker_manifest(path);
    if (!manifest) return {.message = manifest.error()};
    SpeakerManifestUpdate update;
    for (const auto& row : manifest->rows) {
        update.rows.push_back({row.path, row.speaker_name, std::to_string(row.speaker_id),
            std::to_string(row.repeat)});
    }
    update.message = std::format("已载入清单，共 {} 个音频。", manifest->entries.size());
    return update;
}

SpeakerManifestUpdate save_manifest(const std::string& path, const std::vector<SpeakerRowDraft>& drafts,
    std::stop_token stop) {
    std::vector<rvc::train::MultispeakerRow> rows;
    rows.reserve(drafts.size());
    for (const auto& draft : drafts) {
        if (stop.stop_requested()) return {};
        auto folder = trim_copy(draft.path);
        auto name = trim_copy(draft.name);
        const auto id = trim_copy(draft.id);
        const auto repeat = trim_copy(draft.repeat);
        if (folder.empty() && name.empty() && id.empty() && repeat.empty())
            rows.emplace_back();
        else
            rows.push_back({std::move(folder), std::move(name), number(id), number(repeat)});
    }
    const auto built = rvc::train::build_multispeaker_rows(rows, stop);
    if (stop.stop_requested()) return {};
    if (!built) return {.message = built.error()};

    std::string invalid;
    for (const auto row : built->invalid_rows) {
        if (!invalid.empty()) invalid += "、";
        invalid += std::to_string(row);
    }
    if (built->manifest.entries.empty()) {
        return {.message = "清单没有有效音频。" +
            (invalid.empty() ? std::string{} : " 请检查第 " + invalid + " 行。")};
    }
    const auto written = rvc::train::write_multispeaker_manifest(path, built->manifest);
    if (!written) return {.message = written.error()};
    auto message = std::format("已保存清单，共 {} 个说话人、{} 个音频。", built->manifest.speakers.size(),
        built->manifest.entries.size());
    if (!invalid.empty()) message += " 已忽略无效的第 " + invalid + " 行。";
    return {.message = std::move(message), .saved = true};
}

} // namespace

void SpeakerManifestJob::load(std::string path) {
    task_.submit([path = std::move(path)](std::stop_token stop) { return load_manifest(path, stop); });
    busy_ = true;
}

void SpeakerManifestJob::save(std::string path, std::vector<SpeakerRowDraft> rows) {
    task_.submit([path = std::move(path), rows = std::move(rows)](std::stop_token stop) {
        return save_manifest(path, rows, stop);
    });
    busy_ = true;
}

void SpeakerManifestJob::cancel() {
    task_.cancel();
    busy_ = false;
}

std::optional<SpeakerManifestUpdate> SpeakerManifestJob::poll() {
    auto outcome = task_.poll();
    if (!outcome) return std::nullopt;
    busy_ = false;
    if (outcome->first) return std::move(outcome->first);
    try {
        std::rethrow_exception(outcome->second);
    } catch (const std::exception& error) {
        return SpeakerManifestUpdate{.message = error.what()};
    } catch (...) {
        return SpeakerManifestUpdate{.message = "多说话人清单处理失败。"};
    }
}

} // namespace voc
