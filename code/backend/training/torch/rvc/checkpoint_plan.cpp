module voc.training.rvc.checkpoint_plan;
import std;

namespace {
namespace fs = std::filesystem;

// 与 voc::path_join/path_parent/path_stem 相同的字符串口径（UTF-8 字节级、分隔符统一为反斜杠），
// 但不依赖 foundation/Win32，保持本规则模块只依赖 std。
std::string normalize_sep(std::string p) {
    std::replace(p.begin(), p.end(), '/', '\\');
    while (p.size() > 3 && (p.back() == '\\' || p.back() == '/')) p.pop_back();
    return p;
}

std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return normalize_sep(b);
    if (b.empty()) return normalize_sep(a);
    std::string out = a;
    const char last = out.back();
    if (last != '\\' && last != '/') out += '\\';
    return normalize_sep(out + b);
}

std::string parent_path(const std::string& p) {
    const std::string n = normalize_sep(p);
    const std::size_t pos = n.find_last_of('\\');
    if (pos == std::string::npos) return {};
    if (pos == 2 && n.size() > 1 && n[1] == ':') return n.substr(0, 3);
    return n.substr(0, pos);
}

std::string filename_part(const std::string& p) {
    const std::string n = normalize_sep(p);
    const std::size_t pos = n.find_last_of('\\');
    return pos == std::string::npos ? n : n.substr(pos + 1);
}

std::string stem_part(const std::string& p) {
    const std::string f = filename_part(p);
    const std::size_t pos = f.find_last_of('.');
    return pos == std::string::npos ? f : f.substr(0, pos);
}

// UTF-8 string ↔ std::filesystem::path：Windows 上 fs::path(std::string) 按 ANSI 代码页解释，
// 这里统一经 std::u8string 中转（MSVC STL 按 UTF-8 转换），保证中文路径可用。
fs::path path_of(std::string_view utf8) {
    std::u8string text(utf8.size(), u8'\0');
    for (std::size_t i = 0; i < utf8.size(); ++i) {
        text[i] = static_cast<char8_t>(static_cast<unsigned char>(utf8[i]));
    }
    return fs::path(text);
}

std::string utf8_of(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

rvc::train::CheckpointPointerReadStatus read_pointer_file(const std::string& path_text,
                                                          rvc::train::CheckpointPointer& pointer) {
    using Status = rvc::train::CheckpointPointerReadStatus;
    std::error_code error;
    const fs::path path = path_of(path_text);
    const bool exists = fs::exists(path, error);
    if (error) return Status::Unreadable;
    if (!exists) return Status::Missing;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return Status::Unreadable;
    std::string text;
    char buffer[4096];
    while (stream) {
        stream.read(buffer, sizeof(buffer));
        const auto count = stream.gcount();
        if (count > 0) text.append(buffer, static_cast<std::size_t>(count));
    }
    if (stream.bad()) return Status::Unreadable;
    auto parsed = rvc::train::parse_checkpoint_pointer(text);
    if (!parsed) return Status::Corrupt;
    pointer = std::move(*parsed);
    return Status::Parsed;
}

} // namespace

extern "C++" {
namespace rvc::train {

std::optional<CheckpointPointer> parse_checkpoint_pointer(std::string_view text) {
    std::array<std::string, 3> lines;
    std::size_t position = 0;
    std::size_t index = 0;
    while (index < lines.size()) {
        if (position >= text.size()) return std::nullopt;
        const std::size_t newline = text.find('\n', position);
        const std::size_t end = newline == std::string_view::npos ? text.size() : newline;
        std::string_view line = text.substr(position, end - position);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        lines[index].assign(line);
        ++index;
        if (newline == std::string_view::npos) break;
        position = newline + 1;
    }
    if (index < lines.size()) return std::nullopt;
    for (const auto& line : lines) {
        if (line.empty()) return std::nullopt;
    }
    return CheckpointPointer{lines[0], lines[1], lines[2]};
}

std::string format_checkpoint_pointer(const CheckpointPointer& pointer) {
    return pointer.directory + "\n" + pointer.media_path + "\n" + pointer.base_model + "\n";
}

std::string derive_checkpoint_dir(const std::string& output_model) {
    std::string stamp = stem_part(output_model);
    const std::string prefix = "rvc_";
    if (stamp.rfind(prefix, 0) == 0) stamp = stamp.substr(prefix.size());
    if (stamp.empty()) stamp = "run";
    std::string parent = parent_path(output_model);
    if (parent.empty()) parent = ".";
    return join_path(parent, "ckpt_" + stamp);
}

std::string checkpoint_pointer_path(const std::string& output_model) {
    return join_path(parent_path(output_model), "ckpt_latest.txt");
}

bool has_generator_checkpoint(const std::string& dir) {
    if (dir.empty()) return false;
    std::error_code error;
    const fs::path path = path_of(dir);
    if (!fs::is_directory(path, error) || error) return false;
    fs::directory_iterator iterator(path, fs::directory_options::skip_permission_denied, error);
    if (error) return false;
    const fs::directory_iterator end;
    while (iterator != end) {
        std::error_code entry_error;
        const bool is_directory = iterator->is_directory(entry_error);
        if (!entry_error && !is_directory) {
            const std::string name = utf8_of(iterator->path().filename());
            if (name.rfind("G_", 0) == 0 && name.size() > 4 &&
                name.compare(name.size() - 4, 4, ".pth") == 0) {
                return true;
            }
        }
        iterator.increment(error);
        if (error) break;
    }
    return false;
}

CheckpointDirDecision plan_checkpoint_dir(const CheckpointDirRequest& request,
                                          const CheckpointDirObservation& observation) {
    CheckpointDirDecision decision;
    decision.resume_enabled = request.resume;
    decision.explicit_directory = request.resume && !request.explicit_checkpoint_dir.empty();
    // 1. 关闭续训：永远空目录，即使有显式目录；不读指针、不写指针。
    if (!request.resume) {
        decision.directory.clear();
        decision.origin = CheckpointDirOrigin::Disabled;
        decision.fallback = CheckpointDirFallback::None;
        decision.should_write_pointer = false;
        return decision;
    }
    // 2. 续训开启 + 显式目录：严格原样使用，不读取/改写指针，不写指针。
    if (!request.explicit_checkpoint_dir.empty()) {
        decision.directory = request.explicit_checkpoint_dir;
        decision.origin = CheckpointDirOrigin::Explicit;
        decision.fallback = CheckpointDirFallback::None;
        decision.should_write_pointer = false;
        return decision;
    }
    // 3. 自动续训：唯一允许调用层更新 ckpt_latest.txt 的路径。
    decision.should_write_pointer = true;
    const auto derive = [&](CheckpointDirFallback reason) {
        decision.directory = derive_checkpoint_dir(request.output_model);
        decision.origin = CheckpointDirOrigin::Derived;
        decision.fallback = reason;
        return decision;
    };
    switch (observation.pointer_status) {
        case CheckpointPointerReadStatus::Missing:
            return derive(CheckpointDirFallback::PointerMissing);
        case CheckpointPointerReadStatus::Unreadable:
            return derive(CheckpointDirFallback::PointerUnreadable);
        case CheckpointPointerReadStatus::Corrupt:
            return derive(CheckpointDirFallback::PointerCorrupt);
        case CheckpointPointerReadStatus::Parsed:
            break;
    }
    const CheckpointPointer& pointer = observation.pointer;
    if (pointer.directory.empty() || pointer.media_path.empty() || pointer.base_model.empty()) {
        return derive(CheckpointDirFallback::PointerCorrupt);
    }
    if (pointer.media_path != request.media_path) {
        return derive(CheckpointDirFallback::MediaMismatch);
    }
    if (pointer.base_model != request.base_model) {
        return derive(CheckpointDirFallback::BaseModelMismatch);
    }
    if (!observation.generator_checkpoint_present) {
        return derive(CheckpointDirFallback::GeneratorMissing);
    }
    // 4. 指针可解析、三行非空、素材+底模匹配且已有 G_*.pth：沿用指针目录。
    decision.directory = pointer.directory;
    decision.origin = CheckpointDirOrigin::ReusedPointer;
    decision.fallback = CheckpointDirFallback::None;
    return decision;
}

CheckpointDirDecision choose_checkpoint_dir(const CheckpointDirRequest& request) {
    CheckpointDirObservation observation;
    const bool automatic = request.resume && request.explicit_checkpoint_dir.empty();
    if (automatic) {
        observation.pointer_status =
            read_pointer_file(checkpoint_pointer_path(request.output_model), observation.pointer);
        if (observation.pointer_status == CheckpointPointerReadStatus::Parsed &&
            !observation.pointer.directory.empty() &&
            observation.pointer.media_path == request.media_path &&
            observation.pointer.base_model == request.base_model) {
            observation.generator_checkpoint_present =
                has_generator_checkpoint(observation.pointer.directory);
        }
    }
    return plan_checkpoint_dir(request, observation);
}

// —— R06：G/D 成对索引记录与恢复选择 ——

std::string format_train_pair_record(const TrainPairRecord& record) {
    return std::format("rvc-train-pair\tv1\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:016x}", record.save_id,
                       record.kind, record.global_step, record.iteration, record.gan_enabled ? 1 : 0,
                       record.filename, record.size, record.fnv1a64);
}

std::optional<TrainPairRecord> parse_train_pair_record(std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    std::vector<std::string_view> fields;
    std::size_t start = 0;
    while (true) {
        const auto tab = line.find('\t', start);
        if (tab == std::string_view::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    if (fields.size() != 10 || fields[0] != "rvc-train-pair" || fields[1] != "v1") return std::nullopt;
    TrainPairRecord record;
    record.save_id = std::string(fields[2]);
    record.kind = std::string(fields[3]);
    if (record.save_id.empty()) return std::nullopt;
    if (record.kind != "G" && record.kind != "D") return std::nullopt;
    const auto parse_int = [](std::string_view text, std::int64_t& out) {
        if (text.empty()) return false;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
        return error == std::errc{} && end == text.data() + text.size();
    };
    const auto parse_u64 = [](std::string_view text, std::uint64_t& out, int base) {
        if (text.empty()) return false;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out, base);
        return error == std::errc{} && end == text.data() + text.size();
    };
    if (!parse_int(fields[4], record.global_step) || !parse_int(fields[5], record.iteration) ||
        record.global_step < 0 || record.iteration < 0) {
        return std::nullopt;
    }
    if (fields[6] == "1") record.gan_enabled = true;
    else if (fields[6] == "0") record.gan_enabled = false;
    else return std::nullopt;
    record.filename = std::string(fields[7]);
    // 索引只允许引用同目录文件名，拒绝路径分隔符/上级目录，避免损坏索引把恢复引到目录外。
    if (record.filename.empty() || record.filename.find('/') != std::string::npos ||
        record.filename.find('\\') != std::string::npos || record.filename.find("..") != std::string::npos) {
        return std::nullopt;
    }
    if (!parse_u64(fields[8], record.size, 10) || !parse_u64(fields[9], record.fnv1a64, 16)) return std::nullopt;
    return record;
}

std::optional<CheckpointFileDigest> digest_checkpoint_file(const std::filesystem::path& file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) return std::nullopt;
    // FNV-1a 64：只用于检测文件被截断/覆盖/损坏；不是安全哈希。
    std::uint64_t hash = 14695981039346656037ULL;
    std::uint64_t size = 0;
    std::array<char, 1 << 16> buffer{};
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = stream.gcount();
        if (count <= 0) break;
        size += static_cast<std::uint64_t>(count);
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[static_cast<std::size_t>(i)]);
            hash *= 1099511628211ULL;
        }
    }
    if (stream.bad()) return std::nullopt;
    return CheckpointFileDigest{size, hash};
}

bool append_train_pair_records(const std::filesystem::path& dir, const std::vector<TrainPairRecord>& records) {
    if (records.empty()) return true;
    std::error_code error;
    if (!fs::is_directory(dir, error) || error) return false;
    std::ofstream stream(dir / fs::path("train_pairs.txt"), std::ios::binary | std::ios::app);
    if (!stream) return false;
    for (const auto& record : records) {
        std::string line = format_train_pair_record(record);
        line.push_back('\n');
        stream.write(line.data(), static_cast<std::streamsize>(line.size()));
        stream.flush();
        if (!stream) return false;
    }
    stream.close();
    return static_cast<bool>(stream);
}

std::vector<TrainPairRecord> read_train_pair_records(const std::filesystem::path& dir) {
    std::vector<TrainPairRecord> records;
    std::ifstream stream(dir / fs::path("train_pairs.txt"), std::ios::binary);
    if (!stream) return records;
    std::string line;
    while (std::getline(stream, line)) {
        // 崩溃可能留下半行：无法解析的行（含截断的末行）被跳过，其余完整记录仍然有效。
        if (auto parsed = parse_train_pair_record(line); parsed) records.push_back(std::move(*parsed));
    }
    return records;
}

TrainPairSelection select_train_checkpoint_pair(const std::filesystem::path& dir, bool gan_requested) {
    TrainPairSelection selection;
    std::error_code error;
    if (!fs::is_regular_file(dir / fs::path("train_pairs.txt"), error) || error) {
        selection.status = TrainPairSelectionStatus::NoIndex;
        return selection;
    }
    const std::vector<TrainPairRecord> records = read_train_pair_records(dir);
    struct Group {
        std::string save_id;
        std::optional<TrainPairRecord> generator;
        std::vector<TrainPairRecord> discriminators;
    };
    std::vector<Group> groups;  // 按 save_id 首次出现顺序（即保存顺序）排列
    bool saw_any_generator = false;
    for (const auto& record : records) {
        auto found = std::find_if(groups.begin(), groups.end(),
                                  [&](const Group& group) { return group.save_id == record.save_id; });
        if (found == groups.end()) {
            groups.push_back(Group{record.save_id, std::nullopt, {}});
            found = std::prev(groups.end());
        }
        if (record.kind == "G") {
            saw_any_generator = true;
            found->generator = record;
        } else {
            found->discriminators.push_back(record);
        }
    }
    std::string skipped;
    bool saw_gan_generator = false;
    const auto skip = [&](const std::string& text) {
        if (!skipped.empty()) skipped += "；";
        skipped += text;
    };
    for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
        if (!it->generator) {
            skip("save_id=" + it->save_id + " 缺少 G 记录");
            continue;
        }
        const TrainPairRecord& generator = *it->generator;
        if (generator.gan_enabled) saw_gan_generator = true;
        const auto generator_digest = digest_checkpoint_file(dir / path_of(generator.filename));
        if (!generator_digest) {
            skip("跳过 G 检查点 " + generator.filename + "（文件不存在或无法读取）");
            continue;
        }
        if (generator_digest->size != generator.size || generator_digest->fnv1a64 != generator.fnv1a64) {
            skip("跳过 G 检查点 " + generator.filename + "（大小/摘要与保存记录不一致，文件损坏或被替换）");
            continue;
        }
        selection.generator = dir / path_of(generator.filename);
        selection.global_step = generator.global_step;
        selection.iteration = generator.iteration;
        selection.save_id = generator.save_id;
        if (!gan_requested) {
            selection.status = skipped.empty() ? TrainPairSelectionStatus::LatestGenerator
                                                : TrainPairSelectionStatus::FallbackPrevious;
            selection.note = skipped;
            return selection;
        }
        if (!generator.gan_enabled) {
            // 历史非 GAN → 启用 GAN：只恢复 G；判别器由调用方从随机/判别器底模开始，不读任何旧 D。
            selection.discriminator.clear();
            selection.status = TrainPairSelectionStatus::LegacyNonGan;
            selection.note = (skipped.empty() ? "" : skipped + "；") +
                             "最新可用检查点保存时未启用 GAN：只恢复 G，判别器从随机初始化/判别器底模开始，不混用旧 D";
            return selection;
        }
        const TrainPairRecord* matched_discriminator = nullptr;
        std::string discriminator_problem;
        for (const auto& discriminator : it->discriminators) {
            if (discriminator.save_id != generator.save_id ||
                discriminator.global_step != generator.global_step ||
                discriminator.iteration != generator.iteration) {
                discriminator_problem = "D 元数据与 G 不匹配（save_id/global_step/iteration）";
                continue;
            }
            const auto discriminator_digest = digest_checkpoint_file(dir / path_of(discriminator.filename));
            if (!discriminator_digest) {
                discriminator_problem = "D 文件不存在或无法读取";
                continue;
            }
            if (discriminator_digest->size != discriminator.size ||
                discriminator_digest->fnv1a64 != discriminator.fnv1a64) {
                discriminator_problem = "D 文件大小/摘要与保存记录不一致（损坏或被替换）";
                continue;
            }
            matched_discriminator = &discriminator;
            break;
        }
        if (matched_discriminator == nullptr) {
            if (it->discriminators.empty()) discriminator_problem = "缺少 D 记录（上次保存可能中断）";
            else if (discriminator_problem.empty()) discriminator_problem = "D 记录不可用";
            skip("跳过 save_id=" + generator.save_id + " 的 G 检查点 " + generator.filename + "（" +
                 discriminator_problem + "）");
            selection.generator.clear();
            selection.global_step = 0;
            selection.iteration = 0;
            selection.save_id.clear();
            continue;
        }
        selection.discriminator = dir / path_of(matched_discriminator->filename);
        selection.status = skipped.empty() ? TrainPairSelectionStatus::MatchedPair
                                            : TrainPairSelectionStatus::FallbackPrevious;
        selection.note = skipped;
        return selection;
    }
    selection.generator.clear();
    selection.discriminator.clear();
    selection.global_step = 0;
    selection.iteration = 0;
    selection.save_id.clear();
    selection.note = skipped;
    if (saw_gan_generator) {
        selection.status = TrainPairSelectionStatus::MissingDiscriminator;
        if (selection.note.empty()) selection.note = "启用 GAN 的 G 检查点没有完整且元数据匹配的 D 检查点";
    } else {
        selection.status = TrainPairSelectionStatus::NoCheckpoint;
        if (selection.note.empty()) selection.note = saw_any_generator ? "没有可用的 G 检查点" : "索引里没有检查点记录";
    }
    return selection;
}

LegacyPairVerdict judge_checkpoint_pair(const CheckpointPairMeta& meta) {
    if (!meta.generator_loadable) return LegacyPairVerdict::GeneratorUnreadable;
    if (meta.discriminator_present) {
        if (!meta.discriminator_loadable) return LegacyPairVerdict::DiscriminatorCorrupt;
        const bool steps_match = meta.d_global_step == meta.g_global_step &&
                                 meta.d_iteration == meta.g_iteration;
        // save_id 是新增字段：旧检查点至少一侧没有该字段时只比较步数/epoch；两侧都有则必须相同。
        const bool save_id_match = meta.g_save_id.empty() || meta.d_save_id.empty() ||
                                   meta.g_save_id == meta.d_save_id;
        if (!steps_match || !save_id_match) return LegacyPairVerdict::MetadataMismatch;
        return LegacyPairVerdict::MatchedPair;
    }
    // D 缺失：只有明确未启用 GAN（新格式 gan_enabled=false，或旧格式未记录该字段）才允许从随机/底模 D 开始。
    if (meta.g_gan_enabled.value_or(false)) return LegacyPairVerdict::DiscriminatorMissing;
    return LegacyPairVerdict::LegacyNonGan;
}

} // namespace rvc::train
} // extern "C++"
