import std;
import voc.training.rvc.checkpoint_plan;
import rvc.training.amp_state;

namespace {

namespace fs = std::filesystem;
using namespace rvc::train;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

std::string utf8_of(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

void write_file(const fs::path& path, std::string_view text) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream.good()) {
        std::string detail = "write fixture failed: ";
        const auto name = path.u8string();
        detail.append(reinterpret_cast<const char*>(name.data()), name.size());
        throw std::runtime_error(detail);
    }
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
    require(stream.good(), "write fixture data failed");
}

std::string read_file(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    require(stream.good(), "read fixture failed");
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// ============================================================================
// ckpt_latest.txt 解析/格式化与派生目录（纯字符串规则）
// ============================================================================

void check_pointer_format_and_parse() {
    const CheckpointPointer pointer{"C:\\out\\ckpt_1", "C:\\素材\\a.wav", "C:\\底模\\b.pth"};
    const auto text = format_checkpoint_pointer(pointer);
    require(text == "C:\\out\\ckpt_1\nC:\\素材\\a.wav\nC:\\底模\\b.pth\n", "pointer format mismatch");
    auto parsed = parse_checkpoint_pointer(text);
    require(parsed && parsed->directory == pointer.directory && parsed->media_path == pointer.media_path &&
                parsed->base_model == pointer.base_model,
            "pointer roundtrip mismatch");

    parsed = parse_checkpoint_pointer("C:\\out\\ckpt_1\r\nC:\\in\\a.wav\r\nC:\\base\\b.pth\r\n");
    require(parsed && parsed->directory == "C:\\out\\ckpt_1" && parsed->media_path == "C:\\in\\a.wav" &&
                parsed->base_model == "C:\\base\\b.pth",
            "CRLF pointer not accepted");

    parsed = parse_checkpoint_pointer("dir\nmedia\nbase\nextra\n");
    require(parsed && parsed->directory == "dir" && parsed->base_model == "base",
            "extra pointer lines must be ignored");

    parsed = parse_checkpoint_pointer("dir\nmedia\nbase");
    require(parsed && parsed->base_model == "base", "pointer without trailing newline must parse");

    require(!parse_checkpoint_pointer("").has_value(), "empty pointer must be corrupt");
    require(!parse_checkpoint_pointer("dir\n").has_value(), "one-line pointer must be corrupt");
    require(!parse_checkpoint_pointer("dir\nmedia").has_value(), "two-line pointer must be corrupt");
    require(!parse_checkpoint_pointer("dir\nmedia\n").has_value(), "truncated pointer must be corrupt");
    require(!parse_checkpoint_pointer("\nmedia\nbase\n").has_value(), "empty directory line must be corrupt");
    require(!parse_checkpoint_pointer("dir\n\nbase\n").has_value(), "empty media line must be corrupt");
    require(!parse_checkpoint_pointer("dir\nmedia\n\n").has_value(), "empty base line must be corrupt");
    require(!parse_checkpoint_pointer("\r\n\r\n\r\n").has_value(), "CR-only empty lines must be corrupt");
    require(!parse_checkpoint_pointer("garbage without newline").has_value(), "garbage pointer must be corrupt");
}

void check_checkpoint_paths() {
    require(derive_checkpoint_dir("C:/models/rvc_20261215_120000.pth") ==
                "C:\\models\\ckpt_20261215_120000",
            "derive ckpt dir from rvc_<stamp>");
    require(derive_checkpoint_dir("C:\\models\\rvc_level1.pth") == "C:\\models\\ckpt_level1",
            "derive ckpt dir with backslashes");
    require(derive_checkpoint_dir("models/plain.pth") == "models\\ckpt_plain",
            "derive ckpt dir without rvc_ prefix");
    require(derive_checkpoint_dir("C:/a/b/rvc_run.v2.pth") == "C:\\a\\b\\ckpt_run.v2",
            "derive ckpt dir keeps dotted stamp");
    require(derive_checkpoint_dir("rvc_.pth") == ".\\ckpt_run", "empty rvc_ stamp falls back to run");
    require(derive_checkpoint_dir("") == ".\\ckpt_run", "empty output model falls back to .\\ckpt_run");
    require(derive_checkpoint_dir("C:/rvc_7.pth") == "C:\\ckpt_7", "root output model parent");
    require(checkpoint_pointer_path("C:/models/rvc_1.pth") == "C:\\models\\ckpt_latest.txt",
            "pointer path next to output model");
    require(checkpoint_pointer_path("rvc_1.pth") == "ckpt_latest.txt",
            "pointer path without parent stays in current directory");
    require(checkpoint_pointer_path("C:/rvc_1.pth") == "C:\\ckpt_latest.txt",
            "pointer path for root output model");
}

// ============================================================================
// 检查点目录决策（纯函数：不访问文件系统）
// ============================================================================

void check_checkpoint_plan_pure() {
    CheckpointDirRequest request;
    request.resume = true;
    request.output_model = "C:/out/rvc_123.pth";
    request.media_path = "C:/in/a.wav";
    request.base_model = "C:/base/b.pth";
    const std::string derived = "C:\\out\\ckpt_123";
    const CheckpointPointer matching{"C:/out/ckpt_old", "C:/in/a.wav", "C:/base/b.pth"};
    const CheckpointDirObservation good{CheckpointPointerReadStatus::Parsed, matching, true};

    // 1. resume=false：即使显式目录非空、指针完全匹配也永远空目录，且不写指针。
    {
        auto disabled = request;
        disabled.resume = false;
        disabled.explicit_checkpoint_dir = "C:/explicit";
        const auto decision = plan_checkpoint_dir(disabled, good);
        require(decision.directory.empty(), "resume=false must return empty directory");
        require(decision.origin == CheckpointDirOrigin::Disabled, "resume=false origin");
        require(decision.fallback == CheckpointDirFallback::None, "resume=false fallback");
        require(!decision.should_write_pointer, "resume=false must not write pointer");
        require(!decision.resume_enabled && !decision.explicit_directory, "resume=false flags");
    }

    // 2. resume=true + 显式目录：严格原样使用，不被指针改写，也不写指针。
    {
        auto explicit_request = request;
        explicit_request.explicit_checkpoint_dir = "C:/explicit/../custom/";
        auto decision = plan_checkpoint_dir(explicit_request, good);
        require(decision.directory == explicit_request.explicit_checkpoint_dir,
                "explicit directory must be used verbatim");
        require(decision.origin == CheckpointDirOrigin::Explicit, "explicit origin");
        require(decision.fallback == CheckpointDirFallback::None, "explicit fallback");
        require(!decision.should_write_pointer, "explicit directory must not write pointer");
        require(decision.resume_enabled && decision.explicit_directory, "explicit flags");
        // 即使观察到损坏指针/缺 G 检查点，显式目录也完全不受影响。
        const CheckpointDirObservation corrupt{CheckpointPointerReadStatus::Corrupt, {}, false};
        decision = plan_checkpoint_dir(explicit_request, corrupt);
        require(decision.directory == explicit_request.explicit_checkpoint_dir &&
                    decision.origin == CheckpointDirOrigin::Explicit,
                "explicit directory must ignore pointer state");
    }

    // 3. 自动续训：指针可解析、三行非空、素材+底模匹配且已有 G_*.pth → 沿用指针目录。
    {
        const auto decision = plan_checkpoint_dir(request, good);
        require(decision.directory == "C:/out/ckpt_old", "matching pointer must be reused");
        require(decision.origin == CheckpointDirOrigin::ReusedPointer, "reused pointer origin");
        require(decision.fallback == CheckpointDirFallback::None, "reused pointer fallback");
        require(decision.should_write_pointer && decision.resume_enabled && !decision.explicit_directory,
                "automatic resume should update pointer and flags");
    }

    // 4. 自动续训回退：任何缺失/损坏/不匹配都派生 ckpt_<stamp>，并仅由调用层写指针。
    const auto expect_derived = [&](const CheckpointDirObservation& observation,
                                    CheckpointDirFallback expected, std::string_view label) {
        const auto decision = plan_checkpoint_dir(request, observation);
        require(decision.directory == derived, std::string(label) + ": expected derived directory");
        require(decision.origin == CheckpointDirOrigin::Derived, std::string(label) + ": origin");
        require(decision.fallback == expected, std::string(label) + ": fallback reason");
        require(decision.should_write_pointer && decision.resume_enabled && !decision.explicit_directory,
                std::string(label) + ": automatic flags");
    };
    expect_derived({CheckpointPointerReadStatus::Missing, {}, false},
                   CheckpointDirFallback::PointerMissing, "missing pointer");
    expect_derived({CheckpointPointerReadStatus::Unreadable, {}, false},
                   CheckpointDirFallback::PointerUnreadable, "unreadable pointer");
    expect_derived({CheckpointPointerReadStatus::Corrupt, {}, false},
                   CheckpointDirFallback::PointerCorrupt, "corrupt pointer");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "C:/in/other.wav", "C:/base/b.pth"}, true},
                   CheckpointDirFallback::MediaMismatch, "media mismatch");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "C:/in/a.wav", "C:/base/other.pth"}, true},
                   CheckpointDirFallback::BaseModelMismatch, "base model mismatch");
    expect_derived({CheckpointPointerReadStatus::Parsed, matching, false},
                   CheckpointDirFallback::GeneratorMissing, "missing G_*.pth");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"", "C:/in/a.wav", "C:/base/b.pth"}, true},
                   CheckpointDirFallback::PointerCorrupt, "parsed pointer with empty directory");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "", "C:/base/b.pth"}, true},
                   CheckpointDirFallback::PointerCorrupt, "parsed pointer with empty media");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "C:/in/a.wav", ""}, true},
                   CheckpointDirFallback::PointerCorrupt, "parsed pointer with empty base model");
    // 素材不匹配优先于底模/G 检查点原因；底模不匹配优先于 G 检查点原因。
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "C:/in/other.wav", "C:/base/other.pth"}, false},
                   CheckpointDirFallback::MediaMismatch, "both mismatch reports media first");
    expect_derived({CheckpointPointerReadStatus::Parsed,
                    CheckpointPointer{"C:/out/ckpt_old", "C:/in/a.wav", "C:/base/other.pth"}, false},
                   CheckpointDirFallback::BaseModelMismatch, "base mismatch before G check");

    // 无 rvc_ 前缀时同样派生 ckpt_<stamp>。
    {
        auto plain = request;
        plain.output_model = "C:/out/plain.pth";
        const auto decision = plan_checkpoint_dir(
            plain, {CheckpointPointerReadStatus::Missing, {}, false});
        require(decision.directory == "C:\\out\\ckpt_plain" &&
                    decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::PointerMissing,
                "non-rvc output model derivation");
    }
}

// ============================================================================
// 文件系统只读适配器：真实临时目录/指针文件，验证匹配与“不写指针”副作用边界
// ============================================================================

void check_checkpoint_selection_filesystem() {
    const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path root = fs::temp_directory_path() / ("voc-training-check-" + stamp);
    std::error_code error;
    require(fs::create_directories(root, error) && !error, "create temp checkpoint root");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{root};

    const fs::path out_dir = root / fs::path(u8"中文输出");
    const fs::path old_dir_fs = out_dir / "ckpt_old";
    const fs::path preferred_fs = out_dir / "ckpt_run42";
    const fs::path explicit_fs = root / "explicit_dir";
    const fs::path media_fs = root / fs::path(u8"素材.wav");
    const fs::path base_fs = root / fs::path(u8"底模.pth");
    const fs::path pointer_fs = out_dir / "ckpt_latest.txt";
    require(fs::create_directories(out_dir, error) && !error, "create output directory");
    require(fs::create_directories(old_dir_fs, error) && !error, "create old checkpoint directory");

    const std::string output_model = utf8_of(out_dir / "rvc_run42.pth");
    const std::string old_dir = utf8_of(old_dir_fs);
    const std::string preferred = utf8_of(preferred_fs);
    const std::string explicit_dir = utf8_of(explicit_fs);
    const std::string media = utf8_of(media_fs);
    const std::string base = utf8_of(base_fs);
    CheckpointDirRequest request{true, "", output_model, media, base};

    // 缺失指针：派生目录，不创建任何目录/指针。
    {
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::PointerMissing &&
                    decision.should_write_pointer,
                "missing pointer should derive ckpt_<stamp>");
        require(!fs::exists(pointer_fs, error) && !fs::exists(preferred_fs, error),
                "choose_checkpoint_dir must not create pointer or derived directory");
    }

    // 指针存在、素材/底模匹配，但旧目录只有 D_*.pth / 大写后缀 / 目录项 G_*.pth → 必须派生。
    write_file(old_dir_fs / "D_1.pth", "d");
    const std::string pointer_text = format_checkpoint_pointer({old_dir, media, base});
    write_file(pointer_fs, pointer_text);
    {
        auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::GeneratorMissing,
                "directory without G_*.pth must not be reused");
        require(read_file(pointer_fs) == pointer_text, "choice must not modify pointer");
    }
    require(fs::create_directories(old_dir_fs / "G_1.pth", error) && !error, "create fake G dir");
    // Use a different stem: on Windows G_1.PTH aliases the G_1.pth directory above.
    write_file(old_dir_fs / "G_2.PTH", "upper");
    write_file(old_dir_fs / "G_2.pth.bak", "bak");
    {
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred &&
                    decision.fallback == CheckpointDirFallback::GeneratorMissing,
                "directory entries and non-matching G names must not count");
        require(read_file(pointer_fs) == pointer_text, "choice must not modify pointer");
    }
    fs::remove(old_dir_fs / "G_1.pth", error);
    write_file(old_dir_fs / "G_1.pth", "g");
    {
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == old_dir && decision.origin == CheckpointDirOrigin::ReusedPointer &&
                    decision.fallback == CheckpointDirFallback::None && decision.should_write_pointer,
                "matching pointer with G_*.pth should be reused");
        require(read_file(pointer_fs) == pointer_text, "reuse must not modify pointer");
        require(!fs::exists(preferred_fs, error), "reuse must not create derived directory");
    }

    // CRLF 指针与无尾随换行指针均可解析并沿用。
    const std::string crlf_pointer = old_dir + "\r\n" + media + "\r\n" + base + "\r\n";
    write_file(pointer_fs, crlf_pointer);
    {
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == old_dir && decision.origin == CheckpointDirOrigin::ReusedPointer,
                "CRLF pointer should be reused");
        require(read_file(pointer_fs) == crlf_pointer, "CRLF pointer must stay untouched");
    }
    const std::string no_trailing_newline = old_dir + "\n" + media + "\n" + base;
    write_file(pointer_fs, no_trailing_newline);
    {
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == old_dir && decision.origin == CheckpointDirOrigin::ReusedPointer,
                "pointer without trailing newline should be reused");
    }

    // 素材/底模不匹配 → 派生，且不改写指针。
    {
        const std::string other_media = format_checkpoint_pointer({old_dir, media + ".other", base});
        write_file(pointer_fs, other_media);
        auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::MediaMismatch,
                "media mismatch should derive");
        require(read_file(pointer_fs) == other_media, "media mismatch must not modify pointer");

        const std::string other_base = format_checkpoint_pointer({old_dir, media, base + ".other"});
        write_file(pointer_fs, other_base);
        decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::BaseModelMismatch,
                "base model mismatch should derive");
        require(read_file(pointer_fs) == other_base, "base mismatch must not modify pointer");
    }

    // 指针目录不存在 / 已有 G 检查点被移走 → 派生。
    {
        const std::string gone_dir = utf8_of(out_dir / "ckpt_gone");
        const std::string gone_pointer = format_checkpoint_pointer({gone_dir, media, base});
        write_file(pointer_fs, gone_pointer);
        auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::GeneratorMissing,
                "missing pointer directory should derive");
        fs::remove(old_dir_fs / "G_1.pth", error);
        write_file(pointer_fs, pointer_text);
        decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.fallback == CheckpointDirFallback::GeneratorMissing,
                "removed G checkpoint should derive");
        write_file(old_dir_fs / "G_1.pth", "g");
    }

    // 损坏/截断/空白指针 → PointerCorrupt，且内容原样保留（不覆盖、不删除）。
    {
        const std::vector<std::string> corrupt_contents{
            "",
            old_dir + "\n" + media + "\n",
            old_dir + "\n" + media,
            "\n" + media + "\n" + base + "\n",
            old_dir + "\n\n" + base + "\n",
            old_dir + "\n" + media + "\n\n",
            "garbage-without-newline",
        };
        for (const auto& content : corrupt_contents) {
            write_file(pointer_fs, content);
            const auto decision = choose_checkpoint_dir(request);
            require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                        decision.fallback == CheckpointDirFallback::PointerCorrupt,
                    "corrupt pointer should derive with PointerCorrupt");
            require(read_file(pointer_fs) == content, "corrupt pointer must stay byte-identical");
        }
    }

    // 指针文件位置被目录占用 → 不可读 → 派生。
    {
        fs::remove(pointer_fs, error);
        require(fs::create_directories(pointer_fs, error) && !error, "create unreadable pointer fixture");
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::PointerUnreadable,
                "unreadable pointer should derive with PointerUnreadable");
        require(fs::is_directory(pointer_fs, error), "pointer path must remain untouched");
        fs::remove(pointer_fs, error);
    }

    // 显式目录：即使指针完全匹配且旧目录有 G_*.pth，也严格使用显式目录，不读写指针。
    {
        const std::string full_pointer = format_checkpoint_pointer({old_dir, media, base});
        write_file(pointer_fs, full_pointer);
        auto explicit_request = request;
        explicit_request.explicit_checkpoint_dir = explicit_dir;
        const auto decision = choose_checkpoint_dir(explicit_request);
        require(decision.directory == explicit_dir && decision.origin == CheckpointDirOrigin::Explicit &&
                    decision.fallback == CheckpointDirFallback::None && !decision.should_write_pointer &&
                    decision.explicit_directory,
                "explicit directory must win over matching pointer");
        require(read_file(pointer_fs) == full_pointer, "explicit directory must not modify pointer");
        require(!fs::exists(explicit_fs, error), "choose_checkpoint_dir must not create explicit dir");
    }

    // resume=false：即使传了显式目录且指针匹配，也返回空目录，不改指针。
    {
        const std::string full_pointer = format_checkpoint_pointer({old_dir, media, base});
        write_file(pointer_fs, full_pointer);
        auto disabled = request;
        disabled.resume = false;
        disabled.explicit_checkpoint_dir = explicit_dir;
        const auto decision = choose_checkpoint_dir(disabled);
        require(decision.directory.empty() && decision.origin == CheckpointDirOrigin::Disabled &&
                    decision.fallback == CheckpointDirFallback::None && !decision.should_write_pointer &&
                    !decision.explicit_directory,
                "resume=false must yield empty directory");
        require(read_file(pointer_fs) == full_pointer, "resume=false must not modify pointer");
    }

    // 指针删除后回到缺失语义；choose 仍不创建指针。
    {
        fs::remove(pointer_fs, error);
        const auto decision = choose_checkpoint_dir(request);
        require(decision.directory == preferred && decision.origin == CheckpointDirOrigin::Derived &&
                    decision.fallback == CheckpointDirFallback::PointerMissing,
                "deleted pointer should be reported missing");
        require(!fs::exists(pointer_fs, error), "missing pointer must not be created by choose");
    }
}

// ============================================================================
// AMP 纯契约：统一校验（保存/恢复/单测共用）、恢复决策、状态转移、dict helper
// ============================================================================

TrainAmpScalerState amp_state(double scale, std::int64_t tracker, std::int64_t interval,
                               std::int64_t skipped) {
    return TrainAmpScalerState{scale, tracker, interval, skipped};
}

bool same_state(const TrainAmpScalerState& lhs, const TrainAmpScalerState& rhs) {
    return lhs.scale == rhs.scale && lhs.growth_tracker == rhs.growth_tracker &&
           lhs.growth_interval == rhs.growth_interval && lhs.skipped_steps == rhs.skipped_steps;
}

bool contains(const std::string& text, std::string_view needle) {
    return text.find(needle) != std::string::npos;
}

void check_amp_validation_contract() {
    const TrainAmpScalerState defaults;
    require(defaults.scale == 65536.0 && defaults.growth_tracker == 0 &&
                defaults.growth_interval == 2000 && defaults.skipped_steps == 0,
            "AMP default state values");
    require(kAmpGrowthInterval == 2000 && kAmpMaxSkippedSteps >= 1'000'000'000,
            "AMP contract constants");
    require(validate_amp_scaler_state(defaults).has_value(), "default AMP state must be valid");
    require(validate_amp_scaler_state(amp_state(1.0, 0, 2000, 0)).has_value(),
            "minimum scale must be valid");
    require(validate_amp_scaler_state(amp_state(65536.0, 1999, 2000, kAmpMaxSkippedSteps)).has_value(),
            "max tracker and max skipped_steps must be valid");
    require(validate_amp_scaler_state(amp_state(1024.5, 7, 2000, 3)).has_value(),
            "typical restored state must be valid");

    const auto expect_invalid = [&](const TrainAmpScalerState& state, std::string_view needle,
                                    std::string_view label) {
        const auto saved = validate_amp_scaler_state(state);
        require(!saved.has_value(), std::string(label) + ": save validation must reject");
        require(contains(saved.error(), needle),
                std::string(label) + ": unexpected save error: " + saved.error());
        const auto restored = validate_amp_scaler_state(state, kAmpGrowthInterval);
        require(!restored.has_value(), std::string(label) + ": restore validation must reject");
        require(restored.error() == saved.error(),
                std::string(label) + ": save and restore must share the same validation error");
        const auto resolved = resolve_amp_scaler_restore(state, true, kAmpGrowthInterval);
        require(!resolved.has_value(), std::string(label) + ": restore decision must reject");
        require(resolved.error() == saved.error(),
                std::string(label) + ": restore decision must use the same validation error");
    };

    expect_invalid(amp_state(std::numeric_limits<double>::quiet_NaN(), 0, 2000, 0),
                   "AMP scale 无效", "NaN scale");
    expect_invalid(amp_state(std::numeric_limits<double>::infinity(), 0, 2000, 0),
                   "AMP scale 无效", "+inf scale");
    expect_invalid(amp_state(-std::numeric_limits<double>::infinity(), 0, 2000, 0),
                   "AMP scale 无效", "-inf scale");
    expect_invalid(amp_state(0.0, 0, 2000, 0), "AMP scale 无效", "zero scale");
    expect_invalid(amp_state(0.5, 0, 2000, 0), "AMP scale 无效", "scale below 1");
    expect_invalid(amp_state(-2.0, 0, 2000, 0), "AMP scale 无效", "negative scale");

    // growth_interval <= 0 与任何 != 2000 的值在保存/恢复两端都必须被拒绝。
    expect_invalid(amp_state(65536.0, 0, 0, 0), "growth_interval 不一致", "zero growth_interval");
    expect_invalid(amp_state(65536.0, 0, -1, 0), "growth_interval 不一致", "negative growth_interval");
    expect_invalid(amp_state(65536.0, 0, 1999, 0), "growth_interval 不一致", "short growth_interval");
    expect_invalid(amp_state(65536.0, 0, 2001, 0), "growth_interval 不一致", "long growth_interval");
    require(!validate_amp_scaler_state(amp_state(65536.0, 0, 1999, 0)).has_value(),
            "save must no longer accept a state that restore rejects");

    expect_invalid(amp_state(65536.0, -1, 2000, 0), "AMP growth_tracker 越界", "negative tracker");
    expect_invalid(amp_state(65536.0, 2000, 2000, 0), "AMP growth_tracker 越界", "tracker == interval");
    expect_invalid(amp_state(65536.0, 2001, 2000, 0), "AMP growth_tracker 越界", "tracker > interval");
    expect_invalid(amp_state(65536.0, 0, 2000, -1), "AMP skipped_steps", "negative skipped_steps");
    expect_invalid(amp_state(65536.0, 0, 2000, kAmpMaxSkippedSteps + 1), "AMP skipped_steps 超出上限",
                   "skipped_steps above cap");
    expect_invalid(amp_state(65536.0, 0, 2000, std::numeric_limits<std::int64_t>::max()),
                   "AMP skipped_steps 超出上限", "skipped_steps INT64_MAX");

    // 防御性：当前实现传入的 expected_growth_interval 自身非法时同样拒绝。
    {
        const auto bad_current = validate_amp_scaler_state(defaults, 0);
        require(!bad_current.has_value() && contains(bad_current.error(), "当前 growth_interval 非法"),
                "invalid current growth_interval must be rejected");
    }

    // 保存接受 ⇔ 恢复接受：同一校验函数，不再存在“保存接受但恢复拒绝”的矩阵。
    const std::vector<TrainAmpScalerState> matrix{
        defaults,
        amp_state(1.0, 0, 2000, 0),
        amp_state(131072.0, 1999, 2000, kAmpMaxSkippedSteps),
        amp_state(1024.0, 5, 2000, 9),
        amp_state(std::numeric_limits<double>::quiet_NaN(), 0, 2000, 0),
        amp_state(0.25, 0, 2000, 0),
        amp_state(65536.0, 0, 0, 0),
        amp_state(65536.0, 0, -3, 0),
        amp_state(65536.0, 0, 1999, 0),
        amp_state(65536.0, 0, 2001, 0),
        amp_state(65536.0, -1, 2000, 0),
        amp_state(65536.0, 2000, 2000, 0),
        amp_state(65536.0, 0, 2000, -1),
        amp_state(65536.0, 0, 2000, kAmpMaxSkippedSteps + 1),
        amp_state(65536.0, 0, 2000, std::numeric_limits<std::int64_t>::max()),
    };
    for (const auto& state : matrix) {
        const bool save_ok = validate_amp_scaler_state(state).has_value();
        const bool restore_ok = validate_amp_scaler_state(state, kAmpGrowthInterval).has_value();
        const auto resolved = resolve_amp_scaler_restore(state, true, kAmpGrowthInterval);
        require(save_ok == restore_ok, "save/restore validation contract diverged");
        require(save_ok == resolved.has_value(), "restore decision diverged from validation");
    }

    // 恢复决策语义：旧检查点无状态 / AMP 关闭保持现有实现。
    {
        const auto old_checkpoint = resolve_amp_scaler_restore(std::nullopt, true, kAmpGrowthInterval);
        require(old_checkpoint && !old_checkpoint->has_value(),
                "checkpoint without amp_state must keep init_scale (nullopt)");
        const auto old_and_disabled = resolve_amp_scaler_restore(std::nullopt, false, kAmpGrowthInterval);
        require(old_and_disabled && !old_and_disabled->has_value(),
                "AMP off without saved state must stay nullopt");

        const auto corrupt = amp_state(-1.0, 99999, 7, -5);
        const auto ignored = resolve_amp_scaler_restore(corrupt, false, kAmpGrowthInterval);
        require(ignored && !ignored->has_value(),
                "AMP off must ignore saved state even when its range is corrupt");
        const auto enabled_bad = resolve_amp_scaler_restore(corrupt, true, kAmpGrowthInterval);
        require(!enabled_bad.has_value(), "AMP on must reject corrupt saved state");

        const TrainAmpScalerState valid = amp_state(1024.25, 17, 2000, 4);
        const auto restored = resolve_amp_scaler_restore(valid, true, kAmpGrowthInterval);
        require(restored && restored->has_value() && same_state(**restored, valid),
                "AMP on must restore valid saved state unchanged");
        const auto interval_mismatch = resolve_amp_scaler_restore(valid, true, 1000);
        require(!interval_mismatch.has_value() &&
                    contains(interval_mismatch.error(), "growth_interval 不一致"),
                "restore must reject a different current growth_interval");
        const auto state_mismatch =
            resolve_amp_scaler_restore(amp_state(1024.25, 17, 1999, 4), true, kAmpGrowthInterval);
        require(!state_mismatch.has_value() &&
                    contains(state_mismatch.error(), "growth_interval 不一致"),
                "restore must reject a saved state with a different growth_interval");
    }
}

void check_amp_transition() {
    // 连续成功：tracker 递增，未满窗口不放大。
    auto next = advance_amp_scaler_state(amp_state(65536.0, 0, 2000, 0), false);
    require(same_state(next, amp_state(65536.0, 1, 2000, 0)), "AMP success increments tracker");
    next = advance_amp_scaler_state(amp_state(65536.0, 1998, 2000, 5), false);
    require(same_state(next, amp_state(65536.0, 1999, 2000, 5)),
            "AMP success below interval must not grow scale");

    // 达到 growth_interval：scale ×2，tracker 清零。
    next = advance_amp_scaler_state(amp_state(65536.0, 1999, 2000, 5), false);
    require(same_state(next, amp_state(131072.0, 0, 2000, 5)),
            "AMP success at interval must double scale and reset tracker");
    require(validate_amp_scaler_state(next).has_value(), "grown state must remain valid");

    // 溢出：scale 减半（下界 1），tracker 清零，skipped_steps 累加。
    next = advance_amp_scaler_state(amp_state(65536.0, 1999, 2000, 5), true);
    require(same_state(next, amp_state(32768.0, 0, 2000, 6)), "AMP overflow must backoff and count skip");
    next = advance_amp_scaler_state(amp_state(1.0, 1999, 2000, 7), true);
    require(same_state(next, amp_state(1.0, 0, 2000, 8)), "AMP backoff floor must be 1.0");
    next = advance_amp_scaler_state(amp_state(2.0, 1999, 2000, 7), true);
    require(same_state(next, amp_state(1.0, 0, 2000, 8)), "AMP backoff from 2.0 must clamp to 1.0");

    // skipped_steps 饱和：不会越过上限，也不会发生有符号溢出。
    next = advance_amp_scaler_state(amp_state(65536.0, 0, 2000, kAmpMaxSkippedSteps - 1), true);
    require(next.skipped_steps == kAmpMaxSkippedSteps && validate_amp_scaler_state(next).has_value(),
            "skipped_steps must reach and stay valid at cap");
    next = advance_amp_scaler_state(amp_state(65536.0, 0, 2000, kAmpMaxSkippedSteps), true);
    require(next.skipped_steps == kAmpMaxSkippedSteps && validate_amp_scaler_state(next).has_value(),
            "skipped_steps must saturate at cap");
    next = advance_amp_scaler_state(
        amp_state(65536.0, 0, 2000, std::numeric_limits<std::int64_t>::max()), true);
    require(next.skipped_steps == kAmpMaxSkippedSteps && validate_amp_scaler_state(next).has_value(),
            "INT64_MAX skipped_steps must not overflow");
    next = advance_amp_scaler_state(
        amp_state(65536.0, 0, 2000, std::numeric_limits<std::int64_t>::max()), false);
    require(next.skipped_steps == std::numeric_limits<std::int64_t>::max() &&
                next.growth_tracker == 1,
            "non-overflow step must leave skipped_steps unchanged without overflow");

    // 极端有限 scale 翻倍饱和到最大有限值，转移后仍是合法状态。
    next = advance_amp_scaler_state(
        amp_state(std::numeric_limits<double>::max(), 1999, 2000, 0), false);
    require(next.scale == std::numeric_limits<double>::max() && next.growth_tracker == 0 &&
                validate_amp_scaler_state(next).has_value(),
            "AMP scale growth must stay finite and valid");
}

// 与 rvc::io::Value 最小接口一致的纯假 dict，用来无 Torch 测试反序列化模板。
struct FakeValue {
    enum class Kind { Null, Int, Double, String, List, Dict };
    Kind kind = Kind::Null;
    std::int64_t integer = 0;
    double real = 0.0;
    std::string text;
    std::vector<FakeValue> items;
    std::vector<std::pair<std::string, FakeValue>> fields;

    static FakeValue integer_of(std::int64_t value) {
        FakeValue result;
        result.kind = Kind::Int;
        result.integer = value;
        return result;
    }
    static FakeValue real_of(double value) {
        FakeValue result;
        result.kind = Kind::Double;
        result.real = value;
        return result;
    }
    static FakeValue string_of(std::string value) {
        FakeValue result;
        result.kind = Kind::String;
        result.text = std::move(value);
        return result;
    }
    static FakeValue list_of(std::vector<FakeValue> values) {
        FakeValue result;
        result.kind = Kind::List;
        result.items = std::move(values);
        return result;
    }
    static FakeValue dict_of(std::vector<std::pair<std::string, FakeValue>> values) {
        FakeValue result;
        result.kind = Kind::Dict;
        result.fields = std::move(values);
        return result;
    }
    bool is_dict() const { return kind == Kind::Dict; }
    bool is_int() const { return kind == Kind::Int; }
    bool is_double() const { return kind == Kind::Double; }
    std::int64_t as_int() const {
        if (kind != Kind::Int) throw std::runtime_error("fake as_int type mismatch");
        return integer;
    }
    double as_double() const {
        if (kind != Kind::Double) throw std::runtime_error("fake as_double type mismatch");
        return real;
    }
    const FakeValue* find(std::string_view key) const {
        if (kind != Kind::Dict) return nullptr;
        for (const auto& [name, value] : fields) {
            if (std::string_view(name) == key) return &value;
        }
        return nullptr;
    }
};

FakeValue valid_amp_dict() {
    return FakeValue::dict_of({
        {"scale", FakeValue::real_of(65536.0)},
        {"growth_tracker", FakeValue::integer_of(0)},
        {"growth_interval", FakeValue::integer_of(2000)},
        {"skipped_steps", FakeValue::integer_of(3)},
    });
}

FakeValue amp_dict_with(std::string_view key, FakeValue replacement) {
    auto fields = valid_amp_dict().fields;
    for (auto& [name, value] : fields) {
        if (std::string_view(name) == key) value = replacement;
    }
    return FakeValue::dict_of(std::move(fields));
}

void check_amp_dict_helpers() {
    // 序列化字段：顺序、名称、种类、值。
    const TrainAmpScalerState sample = amp_state(32768.5, 17, 2000, 4);
    const auto fields = amp_scaler_state_fields(sample);
    require(fields.size() == 4, "AMP dict field count");
    require(fields[0].name == "scale" && fields[0].kind == AmpScalerFieldKind::Real &&
                fields[0].real_value == 32768.5 && fields[0].integer_value == 0,
            "AMP scale field");
    require(fields[1].name == "growth_tracker" && fields[1].kind == AmpScalerFieldKind::Integer &&
                fields[1].integer_value == 17,
            "AMP growth_tracker field");
    require(fields[2].name == "growth_interval" && fields[2].kind == AmpScalerFieldKind::Integer &&
                fields[2].integer_value == 2000,
            "AMP growth_interval field");
    require(fields[3].name == "skipped_steps" && fields[3].kind == AmpScalerFieldKind::Integer &&
                fields[3].integer_value == 4,
            "AMP skipped_steps field");

    // 往返：字段表 → 假 dict（Real/Integer）→ 模板反序列化 → 原状态。
    {
        std::vector<std::pair<std::string, FakeValue>> entries;
        for (const auto& field : fields) {
            entries.emplace_back(std::string(field.name),
                                 field.kind == AmpScalerFieldKind::Real
                                     ? FakeValue::real_of(field.real_value)
                                     : FakeValue::integer_of(field.integer_value));
        }
        const auto decoded = decode_amp_scaler_state(FakeValue::dict_of(std::move(entries)));
        require(decoded && same_state(*decoded, sample), "AMP dict roundtrip mismatch");
    }

    // scale 允许整数（旧 as_double 语义），其余字段必须是整数。
    {
        auto dict = valid_amp_dict();
        for (auto& [name, value] : dict.fields) {
            if (name == "scale") value = FakeValue::integer_of(65536);
        }
        const auto decoded = decode_amp_scaler_state(dict);
        require(decoded && decoded->scale == 65536.0 && decoded->skipped_steps == 3,
                "AMP integer scale must be accepted");
    }

    // 反序列化只做结构/类型检查，不做范围校验（范围错误由统一校验函数在保存/恢复时拒绝）。
    {
        const auto out_of_range = FakeValue::dict_of({
            {"scale", FakeValue::real_of(-1.0)},
            {"growth_tracker", FakeValue::integer_of(5000)},
            {"growth_interval", FakeValue::integer_of(0)},
            {"skipped_steps", FakeValue::integer_of(-1)},
        });
        const auto decoded = decode_amp_scaler_state(out_of_range);
        require(decoded && decoded->scale == -1.0 && decoded->growth_tracker == 5000 &&
                    decoded->growth_interval == 0 && decoded->skipped_steps == -1,
                "decode must keep type-only semantics");
        require(!validate_amp_scaler_state(*decoded).has_value(),
                "range validation must remain a separate step");
    }

    // 非 dict。
    {
        const auto not_dict = decode_amp_scaler_state(FakeValue::list_of({}));
        require(!not_dict && contains(not_dict.error(), "不是 dict"), "non-dict amp_state must be rejected");
        const auto int_value = decode_amp_scaler_state(FakeValue::integer_of(1));
        require(!int_value && contains(int_value.error(), "不是 dict"), "scalar amp_state must be rejected");
    }

    // 缺少任一必需字段。
    for (const std::string_view missing : {"scale", "growth_tracker", "growth_interval", "skipped_steps"}) {
        auto entries = valid_amp_dict().fields;
        std::erase_if(entries, [&](const auto& entry) {
            return std::string_view(entry.first) == missing;
        });
        const auto decoded = decode_amp_scaler_state(FakeValue::dict_of(std::move(entries)));
        require(!decoded && contains(decoded.error(), "缺少字段") &&
                    contains(decoded.error(), std::string(missing)),
                "AMP dict missing required field: " + std::string(missing));
    }

    // 类型不符。
    {
        auto result = decode_amp_scaler_state(amp_dict_with("scale", FakeValue::string_of("65536")));
        require(!result && result.error() == "cpp_meta.amp_state.scale 不是数值",
                "AMP scale string must be rejected");
        result = decode_amp_scaler_state(amp_dict_with("growth_tracker", FakeValue::real_of(1.0)));
        require(!result && result.error() == "cpp_meta.amp_state.growth_tracker 不是整数",
                "AMP growth_tracker float must be rejected");
        result = decode_amp_scaler_state(amp_dict_with("growth_interval", FakeValue::string_of("2000")));
        require(!result && result.error() == "cpp_meta.amp_state.growth_interval 不是整数",
                "AMP growth_interval string must be rejected");
        result = decode_amp_scaler_state(amp_dict_with("skipped_steps", FakeValue::real_of(0.0)));
        require(!result && result.error() == "cpp_meta.amp_state.skipped_steps 不是整数",
                "AMP skipped_steps float must be rejected");
    }
}

// ============================================================================
// R07（RVC AMP）：全部生成器更新被 GradScaler 跳过 → 零有效更新；后续恢复仍沿用同一状态机
// ============================================================================
void check_amp_all_skipped_then_recovery() {
    // 初始 scale 65536，连续被跳过的 generator step：scale 逐次减半（下界 1），skipped_steps 累加。
    // 训练器在结束时用“本次有效更新数 == 0”判定零更新：不发布可交付模型，只保留诊断断点。
    TrainAmpScalerState state = amp_state(65536.0, 0, 2000, 0);
    for (int step = 0; step < 8; ++step) state = advance_amp_scaler_state(state, true);
    require(state.skipped_steps == 8, "all-skipped generator steps accumulate skipped_steps");
    require(state.scale == 65536.0 / 256.0 && state.growth_tracker == 0,
            "eight skipped updates halve the scale each time and reset growth_tracker");
    require(validate_amp_scaler_state(state).has_value(), "all-skipped state must stay valid for checkpointing");

    // 全部跳过之后恢复：成功 step 不再增加 skipped_steps，只推进 growth_tracker。
    TrainAmpScalerState recovered = advance_amp_scaler_state(state, false);
    require(recovered.skipped_steps == 8 && recovered.growth_tracker == 1 && recovered.scale == 256.0,
            "first successful update after all-skip keeps skip history and advances tracker");
    // 满 growth_interval 个连续成功 step 后 scale 放大，跳过历史保留。
    for (int step = 0; step < 1999; ++step) recovered = advance_amp_scaler_state(recovered, false);
    require(recovered.scale == 512.0 && recovered.growth_tracker == 0 && recovered.skipped_steps == 8 &&
                validate_amp_scaler_state(recovered).has_value(),
            "recovery after all-skip grows scale at growth_interval and stays valid");

    // scale 已到 1.0 下界仍继续跳过：计数继续累加、scale 保持 1.0；随后成功恢复。
    TrainAmpScalerState at_floor = amp_state(1.0, 0, 2000, 0);
    for (int step = 0; step < 3; ++step) at_floor = advance_amp_scaler_state(at_floor, true);
    require(at_floor.scale == 1.0 && at_floor.skipped_steps == 3 && at_floor.growth_tracker == 0,
            "skips at scale floor keep counting");
    TrainAmpScalerState floor_recovered = advance_amp_scaler_state(at_floor, false);
    require(floor_recovered.scale == 1.0 && floor_recovered.skipped_steps == 3 &&
                floor_recovered.growth_tracker == 1,
            "success at scale floor is not treated as a skip");
}

} // namespace

int main() {
    try {
        check_pointer_format_and_parse();
        check_checkpoint_paths();
        check_checkpoint_plan_pure();
        check_checkpoint_selection_filesystem();
        check_amp_validation_contract();
        check_amp_transition();
        check_amp_dict_helpers();
        check_amp_all_skipped_then_recovery();
        std::println("backend.training checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.training failed: {}", error.what());
        return 1;
    }
}
