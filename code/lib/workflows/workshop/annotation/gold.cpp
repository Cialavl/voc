#include "lib/workflows/workshop/annotation/gold.h"

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <string_view>

namespace voc::vocsp {
namespace {

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::string current;
    for (const char c : line) {
        if (c == '\t') {
            out.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    out.push_back(current);
    return out;
}

bool is_decimal_int(std::string_view s) {
    if (s.empty() || s.size() > 9) return false;
    for (const char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

// TSV 单元格：制表/换行会破坏列结构，统一压成空格
std::string cell(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) out += (c == '\t' || c == '\r' || c == '\n') ? ' ' : c;
    return voc::trim_copy(out);
}

// 线性插值分位（与旧 score_gold 口径一致）
double quantile_of(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double pos = q * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(pos);
    const auto hi = std::min(lo + 1, values.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

} // namespace

// ---------------------------------------------------------------- 诊断解析

bool read_diagnostics(const std::string& path, std::vector<DiagnosticsRow>& out, std::string& error) {
    out.clear();
    const std::string content = voc::read_text_file(path);
    if (content.empty()) {
        error = "诊断文件为空或不存在：" + path;
        return false;
    }

    // 诊断是 append 写的：同一 idx 以最后一次为准
    std::map<int, DiagnosticsRow> latest;
    std::size_t start = 0;
    while (start <= content.size()) {
        std::size_t end = content.find('\n', start);
        if (end == std::string::npos) end = content.size();
        std::string line = content.substr(start, end - start);
        start = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        const auto parts = split_tabs(line);
        if (parts.size() < 10) continue;          // 统计行 / 表头
        if (!is_decimal_int(parts[0])) continue;  // 表头首列是 "idx"

        DiagnosticsRow row;
        row.idx = std::atoi(parts[0].c_str());
        row.start = std::atof(parts[1].c_str());
        row.end = std::atof(parts[2].c_str());
        row.alignment = std::atof(parts[3].c_str());
        row.text = std::atof(parts[4].c_str());
        row.duration = std::atof(parts[5].c_str());
        row.boundary = std::atof(parts[6].c_str());
        row.vad = std::atof(parts[7].c_str());
        row.decision = cell(parts[8]);
        row.flags = cell(parts[9]);
        latest[row.idx] = std::move(row);
    }

    if (latest.empty()) {
        error = "诊断文件里没有解析到任何行（格式不符）：" + path;
        return false;
    }
    out.reserve(latest.size());
    for (auto& entry : latest) out.push_back(std::move(entry.second));
    return true;
}

// ---------------------------------------------------------------- 抽样

// 组内抽样：按时长分桶、按比例分配名额（种子固定，可复现）
namespace {

std::vector<int> sample_positions(const std::vector<DiagnosticsRow>& rows, const std::vector<int>& pool, int count,
                                  std::mt19937& rng) {
    std::vector<int> out;
    if (count <= 0 || pool.empty()) return out;
    count = std::min(count, static_cast<int>(pool.size()));

    constexpr int kBuckets = 4;
    constexpr double kEdges[3] = {2.5, 5.0, 8.0};
    std::vector<std::vector<int>> buckets(kBuckets);
    for (const int pos : pool) {
        const double dur = rows[static_cast<std::size_t>(pos)].end - rows[static_cast<std::size_t>(pos)].start;
        int b = 0;
        while (b < kBuckets - 1 && dur >= kEdges[b]) ++b;
        buckets[static_cast<std::size_t>(b)].push_back(pos);
    }
    for (auto& bucket : buckets) std::shuffle(bucket.begin(), bucket.end(), rng);

    std::vector<int> quota(kBuckets, 0);
    int assigned = 0;
    for (int b = 0; b < kBuckets; ++b) {
        const double want = static_cast<double>(count) * static_cast<double>(buckets[static_cast<std::size_t>(b)].size()) /
                            static_cast<double>(pool.size());
        quota[static_cast<std::size_t>(b)] = static_cast<int>(want + 0.5);
        quota[static_cast<std::size_t>(b)] =
            std::min(quota[static_cast<std::size_t>(b)], static_cast<int>(buckets[static_cast<std::size_t>(b)].size()));
        assigned += quota[static_cast<std::size_t>(b)];
    }
    for (int b = 0; b < kBuckets && assigned < count; ++b) {
        while (assigned < count &&
               quota[static_cast<std::size_t>(b)] < static_cast<int>(buckets[static_cast<std::size_t>(b)].size())) {
            ++quota[static_cast<std::size_t>(b)];
            ++assigned;
        }
    }
    for (int b = 0; b < kBuckets; ++b)
        for (int k = 0; k < quota[static_cast<std::size_t>(b)]; ++k)
            out.push_back(buckets[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)]);

    if (static_cast<int>(out.size()) < count) {
        const std::set<int> have(out.begin(), out.end());
        for (const int pos : pool) {
            if (static_cast<int>(out.size()) >= count) break;
            if (have.count(pos) == 0) out.push_back(pos);
        }
    }
    if (static_cast<int>(out.size()) > count) {
        std::shuffle(out.begin(), out.end(), rng);
        out.resize(static_cast<std::size_t>(count));
    }
    return out;
}

} // namespace

std::vector<int> pick_cuts(const std::vector<DiagnosticsRow>& rows, int sample, unsigned seed,
                           int include_failures) {
    std::vector<int> out;
    if (rows.empty() || sample <= 0) return out;

    const int n = static_cast<int>(rows.size());
    const int target = std::min(sample, n);
    std::mt19937 rng(seed);

    // 分两组：入库候选（accepted/review）与 rejected。
    // 预算 70/30：入库片段是对外指标的主体，rejected 保留足量用于看"该拒的到底烂在哪"。
    std::vector<int> shipped;
    std::vector<int> rejected;
    for (int i = 0; i < n; ++i) {
        if (rows[static_cast<std::size_t>(i)].decision == "rejected")
            rejected.push_back(i);
        else
            shipped.push_back(i);
    }

    int want_rejected = static_cast<int>(std::lround(static_cast<double>(target) * 0.3));
    want_rejected = std::min(want_rejected, static_cast<int>(rejected.size()));
    if (include_failures > 0)
        want_rejected = std::min(std::max(want_rejected, include_failures), static_cast<int>(rejected.size()));
    int want_shipped = std::min(target - want_rejected, static_cast<int>(shipped.size()));
    want_rejected = std::min(target - want_shipped, static_cast<int>(rejected.size()));

    auto taken = sample_positions(rows, shipped, want_shipped, rng);
    const auto taken_rejected = sample_positions(rows, rejected, want_rejected, rng);
    taken.insert(taken.end(), taken_rejected.begin(), taken_rejected.end());

    // 名额没排满（某一组行数不足）时从剩余行补足
    if (static_cast<int>(taken.size()) < target) {
        const std::set<int> have(taken.begin(), taken.end());
        std::vector<int> rest;
        for (int i = 0; i < n; ++i)
            if (have.count(i) == 0) rest.push_back(i);
        std::shuffle(rest.begin(), rest.end(), rng);
        for (const int pos : rest) {
            if (static_cast<int>(taken.size()) >= target) break;
            taken.push_back(pos);
        }
    }

    out.reserve(taken.size());
    for (const int pos : taken) out.push_back(rows[static_cast<std::size_t>(pos)].idx);
    std::sort(out.begin(), out.end());
    return out;
}

// ---------------------------------------------------------------- 标注表

std::string build_cut_sheet(const std::vector<DiagnosticsRow>& rows, const std::vector<std::string>& blocks,
                            const std::vector<int>& picked) {
    const std::set<int> picked_set(picked.begin(), picked.end());

    std::string out;
    out.reserve(rows.size() * 64 + 256);
    out += "\xEF\xBB\xBF";   // UTF-8 BOM：Excel 直接打开不乱码
    out += "idx\tpick\tcut_s\tgold_cut_s\tstratum\tnote\tdur_s\tdecision\tstart_s\tend_s\ttext\n";
    for (const auto& row : rows) {
        const std::string text = (row.idx >= 0 && static_cast<std::size_t>(row.idx) < blocks.size())
                                     ? blocks[static_cast<std::size_t>(row.idx)]
                                     : std::string();
        out += std::format("{}\t{}\t{:.2f}\t\t\t\t{:.2f}\t{}\t{:.2f}\t{:.2f}\t{}\n", row.idx,
                           picked_set.count(row.idx) > 0 ? 1 : 0, row.end, row.end - row.start, row.decision,
                           row.start, row.end, cell(text));
    }
    return out;
}

bool read_cut_sheet(const std::string& path, std::vector<GoldCutRow>& out, std::string& error) {
    out.clear();
    const std::string content = voc::read_text_file(path);
    if (content.empty()) {
        error = "标注表为空或不存在：" + path;
        return false;
    }
    std::size_t start = 0;
    bool header = true;
    while (start <= content.size()) {
        std::size_t end = content.find('\n', start);
        if (end == std::string::npos) end = content.size();
        std::string line = content.substr(start, end - start);
        start = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (header) {
            header = false;
            continue;
        }
        const auto parts = split_tabs(line);
        if (parts.size() < 10 || !is_decimal_int(parts[0])) continue;

        GoldCutRow row;
        row.idx = std::atoi(parts[0].c_str());
        row.pick = std::atoi(parts[1].c_str()) != 0;
        row.cut = std::atof(parts[2].c_str());
        row.sheet_cut = row.cut;   // 探针是围绕这个切点生成的
        if (!parts[3].empty()) row.gold_cut = std::atof(parts[3].c_str());
        row.stratum = cell(parts[4]);
        row.note = cell(parts[5]);
        row.duration = std::atof(parts[6].c_str());
        row.decision = cell(parts[7]);
        row.start = std::atof(parts[8].c_str());
        row.end = std::atof(parts[9].c_str());
        if (parts.size() > 10) row.text = cell(parts[10]);
        out.push_back(std::move(row));
    }
    if (out.empty()) {
        error = "标注表里没有解析到任何行：" + path;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- 切点打分

CutScore score_cuts(const std::vector<GoldCutRow>& rows) {
    CutScore score;
    score.rows = static_cast<int>(rows.size());

    std::vector<double> errors;
    std::vector<double> signed_errors;
    std::vector<double> sampled_errors;
    std::map<std::string, std::vector<double>> stratum_errors;
    std::map<std::string, double> stratum_signed;
    std::map<std::string, int> stratum_count;
    std::map<std::string, std::vector<double>> decision_errors;
    std::map<std::string, double> decision_signed;
    std::map<std::string, int> decision_count;

    for (const auto& row : rows) {
        if (row.note.find("masked") != std::string::npos) {
            ++score.masked;
            continue;
        }
        if (row.gold_cut < 0.0) continue;

        // 两种填法都认：
        //   ① 探针里听到的位置（0–3.2s，切点在 1.600s）→ 自动换算成整轨时间；
        //   ② 整轨绝对时间 → 原值使用。
        // 判据：数值落在探针量程内、且离 cut_s 超过 2s（绝对时间不可能差这么远）。
        double gold = row.gold_cut;
        const double probe_base = row.sheet_cut > 0.0 ? row.sheet_cut : row.cut;
        if (gold <= 3.3 && std::fabs(gold - probe_base) > 2.0) {
            // 探针内时间 → 整轨时间：基准必须是**生成探针时的切点**（sheet_cut），
            // 用 --run 的新切点换算会把该版本相对旧版的位移算进误差里。
            gold = probe_base + (gold - kGoldProbeCenter);
            ++score.converted;
        }
        if (std::fabs(gold - row.cut) > 1.7) {
            ++score.suspicious;
            score.suspicious_idx.push_back(row.idx);
        }
        ++score.annotated;

        const double error_ms = std::fabs(gold - row.cut) * 1000.0;
        const double signed_ms = (row.cut - gold) * 1000.0;   // 正 = 管线切晚了
        errors.push_back(error_ms);
        signed_errors.push_back(signed_ms);
        if (error_ms <= 50.0) ++score.within_50;
        if (error_ms <= 100.0) ++score.within_100;
        if (error_ms <= 300.0) ++score.within_300;

        if (row.pick) {
            ++score.sampled_annotated;
            sampled_errors.push_back(error_ms);
        }
        if (!row.stratum.empty()) {
            const std::string key = cell(row.stratum);
            stratum_errors[key].push_back(error_ms);
            stratum_signed[key] += signed_ms;
            stratum_count[key] += 1;
        }
        if (!row.decision.empty()) {
            const std::string key = cell(row.decision);
            decision_errors[key].push_back(error_ms);
            decision_signed[key] += signed_ms;
            decision_count[key] += 1;
        }
    }
    for (const auto& row : rows)
        if (row.pick) ++score.sampled_rows;

    score.median_ms = quantile_of(errors, 0.5);
    score.p95_ms = quantile_of(errors, 0.95);
    if (!signed_errors.empty()) {
        double sum = 0.0;
        for (const double v : signed_errors) sum += v;
        score.mean_signed_ms = sum / static_cast<double>(signed_errors.size());
    }
    for (const auto& entry : stratum_errors) {
        CutScore::Stratum item;
        item.name = entry.first;
        item.n = static_cast<int>(entry.second.size());
        item.median_ms = quantile_of(entry.second, 0.5);
        item.signed_ms = stratum_count[entry.first] > 0
                             ? stratum_signed[entry.first] / static_cast<double>(stratum_count[entry.first])
                             : 0.0;
        score.strata.push_back(std::move(item));
    }
    std::sort(score.strata.begin(), score.strata.end(),
              [](const auto& a, const auto& b) { return a.name < b.name; });
    for (const auto& entry : decision_errors) {
        CutScore::Stratum item;
        item.name = entry.first;
        item.n = static_cast<int>(entry.second.size());
        item.median_ms = quantile_of(entry.second, 0.5);
        item.signed_ms = decision_count[entry.first] > 0
                             ? decision_signed[entry.first] / static_cast<double>(decision_count[entry.first])
                             : 0.0;
        score.decisions.push_back(std::move(item));
    }
    std::sort(score.decisions.begin(), score.decisions.end(),
              [](const auto& a, const auto& b) { return a.name < b.name; });
    return score;
}

// ---------------------------------------------------------------- 旧接口（兼容）

std::string build_gold_template(const std::string& voices_dir) {
    std::string out = "name\tstart_s\tend_s\ttext\tgold_start_s\tgold_end_s\tverdict\tsource_wav\n";
    for (const auto& entry : voc::list_directory(voices_dir)) {
        if (!entry.directory) continue;
        const std::string text_path = voc::path_join(entry.path, "source.txt");
        if (!voc::path_exists(text_path)) continue;

        double start = 0.0;
        double end = 0.0;
        const std::string from = voc::read_text_file(voc::path_join(entry.path, "from.txt"));
        const auto marker = from.find("时间:");
        if (marker != std::string::npos) {
            const auto open = from.find('[', marker);
            const auto close = open == std::string::npos ? std::string::npos : from.find(']', open);
            if (open != std::string::npos && close != std::string::npos) {
                const std::string range = from.substr(open + 1, close - open - 1);
                const auto dash = range.find("s-");
                if (dash != std::string::npos) {
                    start = std::atof(range.substr(0, dash).c_str());
                    end = std::atof(range.substr(dash + 2).c_str());
                }
            }
        }

        std::string text = voc::read_text_file(text_path);
        std::replace(text.begin(), text.end(), '\t', ' ');
        std::replace(text.begin(), text.end(), '\n', ' ');
        std::replace(text.begin(), text.end(), '\r', ' ');
        out += std::format("{}\t{:.2f}\t{:.2f}\t{}\t\t\t\t{}\n", entry.name, start, end, text,
                           voc::path_join(entry.path, "source.wav"));
    }
    return out;
}

std::vector<GoldRow> read_gold(const std::string& path) {
    std::vector<GoldRow> rows;
    std::ifstream f(voc::to_path(path), std::ios::binary);
    if (!f) return rows;
    std::string line;
    bool header = true;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (header) {
            header = false;
            continue;
        }
        const auto parts = split_tabs(line);
        if (parts.size() < 7) continue;
        GoldRow row;
        row.name = parts[0];
        row.start = std::atof(parts[1].c_str());
        row.end = std::atof(parts[2].c_str());
        row.text = parts[3];
        if (!parts[4].empty()) row.gold_start = std::atof(parts[4].c_str());
        if (!parts[5].empty()) row.gold_end = std::atof(parts[5].c_str());
        row.verdict = parts[6];
        rows.push_back(std::move(row));
    }
    return rows;
}

GoldScore score_gold(const std::vector<GoldRow>& rows) {
    GoldScore score;
    score.rows = static_cast<int>(rows.size());
    std::vector<double> errors;

    for (const auto& row : rows) {
        if (row.verdict == "reject") {
            ++score.rejected_marked;
            continue;
        }
        // 注意：keep 记 0 会把结果虚高（中位数偏乐观），新流程请用切点口径
        if (row.verdict == "keep") {
            ++score.scored;
            errors.push_back(0.0);
            ++score.within_50;
            ++score.within_100;
            ++score.within_300;
            continue;
        }
        if (row.gold_start < 0.0 && row.gold_end < 0.0) continue;
        ++score.scored;

        double error_ms = 0.0;
        if (row.gold_start >= 0.0) error_ms = std::max(error_ms, std::fabs(row.gold_start - row.start) * 1000.0);
        if (row.gold_end >= 0.0) error_ms = std::max(error_ms, std::fabs(row.gold_end - row.end) * 1000.0);
        errors.push_back(error_ms);

        if (error_ms <= 50.0) ++score.within_50;
        if (error_ms <= 100.0) ++score.within_100;
        if (error_ms <= 300.0) ++score.within_300;
    }

    if (!errors.empty()) {
        score.median_ms = quantile_of(errors, 0.5);
        score.p95_ms = quantile_of(errors, 0.95);
    }
    return score;
}

// ---------------------------------------------------------------- 小工具

std::string read_first_line(const std::string& path) {
    const std::string content = voc::read_text_file(path);
    if (content.empty()) return {};
    std::size_t end = content.find('\n');
    if (end == std::string::npos) end = content.size();
    std::string line = content.substr(0, end);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
        static_cast<unsigned char>(line[1]) == 0xBB && static_cast<unsigned char>(line[2]) == 0xBF)
        line.erase(0, 3);
    return line;
}

} // namespace voc::vocsp
