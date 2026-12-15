#include <boost/json.hpp>
import std;
import voc.foundation.paths;
import voc.workflows.workshop.project.slice_project;

namespace voc {
namespace {
namespace json = boost::json;

json::object issue_to_json(const SliceIssue& issue) {
    json::object out;
    out["code"] = issue.code;
    out["message"] = issue.message;
    out["severity"] = issue.severity;
    return out;
}

json::object cut_to_json(const SliceCut& cut) {
    json::object out;
    out["id"] = cut.id;
    if (cut.source_block > 0) out["source_block"] = cut.source_block;
    out["start_sample"] = SliceProject::sample(cut.start);
    out["end_sample"] = SliceProject::sample(cut.end);
    out["approximate"] = cut.approximate;
    out["confirmed"] = cut.confirmed;
    out["review_reason"] = cut.review_reason;
    out["start"] = cut.start;
    out["end"] = cut.end;
    out["text"] = cut.text;
    if (!cut.recognized_text.empty()) out["recognized_text"] = cut.recognized_text;
    out["language"] = cut.language;
    out["confidence"] = cut.confidence;
    json::array issues;
    for (const SliceIssue& issue : cut.issues) issues.push_back(issue_to_json(issue));
    out["issues"] = std::move(issues);
    return out;
}

std::string json_string(const json::value& value, std::string_view key, const std::string& fallback = {}) {
    if (!value.is_object()) return fallback;
    const auto& obj = value.as_object();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->value().is_string()) return fallback;
    return std::string(it->value().as_string());
}

double json_number(const json::value& value, std::string_view key, double fallback = 0.0) {
    if (!value.is_object()) return fallback;
    const auto& obj = value.as_object();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->value().is_number()) return fallback;
    return it->value().to_number<double>();
}

} // namespace

std::string SliceProject::to_json_text(std::string& error) const {
    json::object root;
    root["version"] = kVersion;
    root["edit_rate"] = kEditRate;
    root["name"] = name;
    root["character"] = character;
    root["raw_dir"] = raw_dir;
    root["language"] = language;
    root["notes"] = notes;
    root["excluded"] = json::value_from(excluded);
    json::object audio_obj;
    audio_obj["source_path"] = audio.source_path;
    audio_obj["source_sample_rate"] = audio.source_sample_rate;
    audio_obj["source_channels"] = audio.source_channels;
    audio_obj["source_bits"] = audio.source_bits;
    audio_obj["source_seconds"] = audio.source_seconds;
    root["audio"] = std::move(audio_obj);
    json::array cut_array;
    for (const SliceCut& cut : cuts) cut_array.push_back(cut_to_json(cut));
    root["cuts"] = std::move(cut_array);
    try {
        return json::serialize(root);
    } catch (const std::exception& e) {
        error = std::string("切点文件序列化失败：") + e.what();
        return {};
    }
}

bool SliceProject::save_json(const std::string& path, std::string& error) const {
    const std::string text = to_json_text(error);
    if (text.empty()) return false;
    // 独立保存工程同样走“临时文件 + 替换”：写入中断时不能截断上一完整版本。
    StagedOutput staged;
    if (!staged.stage_text(path, text, error)) return false;
    return staged.commit(error);
}

bool SliceProject::load_json(const std::string& path, std::string& error) {
    std::ifstream file(to_path(path), std::ios::binary);
    if (!file) {
        error = "无法读取切点文件：" + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    boost::system::error_code ec;
    json::value root = json::parse(text, ec);
    if (ec || !root.is_object()) {
        error = "切点文件 JSON 解析失败";
        return false;
    }
    if (json_number(root, "edit_rate", kEditRate) != kEditRate) {
        error = "切点文件编辑采样率不是 24 kHz";
        return false;
    }
    name = json_string(root, "name");
    character = json_string(root, "character");
    raw_dir = json_string(root, "raw_dir");
    language = json_string(root, "language", "zh");
    notes = json_string(root, "notes");
    excluded.clear();
    if (const auto* lines = root.as_object().if_contains("excluded"); lines && lines->is_array())
        for (const auto& line : lines->as_array())
            if (line.is_string()) excluded.emplace_back(line.as_string());
    if (root.as_object().contains("audio") && root.as_object().at("audio").is_object()) {
        const json::value& a = root.as_object().at("audio");
        audio.source_path = json_string(a, "source_path");
        audio.source_sample_rate = static_cast<int>(json_number(a, "source_sample_rate"));
        audio.source_channels = static_cast<int>(json_number(a, "source_channels"));
        audio.source_bits = static_cast<int>(json_number(a, "source_bits"));
        audio.source_seconds = json_number(a, "source_seconds");
    }
    cuts.clear();
    if (root.as_object().contains("cuts") && root.as_object().at("cuts").is_array()) {
        for (const json::value& item : root.as_object().at("cuts").as_array()) {
            if (!item.is_object()) continue;
            SliceCut cut;
            cut.id = static_cast<int>(json_number(item, "id", static_cast<double>(cuts.size() + 1)));
            const auto& obj = item.as_object();
            const auto flag = [&](const char* key) {
                const auto* value = obj.if_contains(key);
                return value && value->is_bool() && value->as_bool();
            };
            if (obj.contains("start_sample") || obj.contains("end_sample")) {
                const auto* first = obj.if_contains("start_sample");
                const auto* last = obj.if_contains("end_sample");
                if (!first || !last || !first->is_int64() || !last->is_int64()) {
                    error = "切点采样范围不完整或格式错误";
                    return false;
                }
                cut.start = seconds(first->as_int64());
                cut.end = seconds(last->as_int64());
                cut.approximate = flag("approximate");
            } else {
                cut.start = json_number(item, "start");
                cut.end = json_number(item, "end");
                cut.approximate = true;
            }
            cut.confirmed = flag("confirmed");
            if (const auto* block = obj.if_contains("source_block"); block && block->is_int64() &&
                block->as_int64() > 0 && block->as_int64() <= std::numeric_limits<int>::max())
                cut.source_block = static_cast<int>(block->as_int64());
            cut.review_reason = json_string(item, "review_reason");
            cut.text = json_string(item, "text");
            cut.recognized_text = json_string(item, "recognized_text");
            cut.language = json_string(item, "language", language);
            cut.confidence = json_number(item, "confidence", -1.0);
            cuts.push_back(std::move(cut));
        }
    }
    if (audio.source_path.empty() && cuts.empty()) {
        error = "切点文件里没有音频路径或切点";
        return false;
    }
    recheck();
    return true;
}

} // namespace voc
