module gsv.training.publication;
import std;

extern "C++" {
namespace gsv::train {
namespace {
namespace fs = std::filesystem;

std::optional<fs::path> find_latest_s1_checkpoint(const fs::path& out_dir) {
    std::error_code ec;
    if (!fs::is_directory(out_dir, ec)) {
        return std::nullopt;
    }
    std::optional<fs::path> latest;
    std::pair<std::int64_t,std::int64_t> best{-1,-1};
    const auto integer = [](std::string_view text) -> std::optional<std::int64_t> {
        std::int64_t value = 0;
        const auto [end,error] = std::from_chars(text.data(),text.data()+text.size(),value);
        if (error != std::errc{} || end != text.data()+text.size() || value < 0) return {};
        return value;
    };
    for (const auto& dir : {out_dir, out_dir/"ckpt"}) {
      if (!fs::is_directory(dir,ec)) continue;
      for (const fs::directory_entry& entry : fs::directory_iterator(dir,ec)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto bytes = entry.path().filename().u8string();
        const std::string name(bytes.begin(), bytes.end());
        constexpr std::string_view prefix = "s1_ckpt_e";
        constexpr std::string_view suffix = ".pt";
        const std::string_view text(name);
        std::pair<std::int64_t,std::int64_t> order;
        if (text.starts_with(prefix) && text.ends_with(suffix)) {
            const auto epoch = integer(text.substr(prefix.size(),text.size()-prefix.size()-suffix.size()));
            if (!epoch) continue;
            // Native end-of-epoch records also contain any pending gradients.
            order = {*epoch,std::numeric_limits<std::int64_t>::max()};
        } else if (text.starts_with("epoch=") && text.ends_with(".ckpt")) {
            const auto marker = text.find("-step=",6);
            if (marker == text.npos) continue;
            const auto epoch = integer(text.substr(6,marker-6));
            const auto step = integer(text.substr(marker+6,text.size()-marker-11));
            if (!epoch || !step || *epoch == std::numeric_limits<std::int64_t>::max()) continue;
            order = {*epoch+1,*step};
        } else continue;
        if (order > best) {
            best = order;
            latest = entry.path();
        }
      }
    }
    if (!latest && fs::is_regular_file(out_dir/"ckpt"/"last.ckpt",ec)) return out_dir/"ckpt"/"last.ckpt";
    return latest;
}

constexpr std::string_view kLatestCheckpointId = "233333333333";

std::optional<fs::path> find_latest_g_checkpoint(const fs::path& out_dir, std::string_view prefix) {
    std::error_code ec;
    if (!fs::is_directory(out_dir, ec)) {
        return std::nullopt;
    }
    std::optional<fs::path> latest;
    std::optional<fs::path> fixed;
    std::int64_t best_step = -1;
    for (const fs::directory_entry& entry : fs::directory_iterator(out_dir, ec)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto bytes = entry.path().filename().u8string();
        const std::string name(bytes.begin(), bytes.end());
        constexpr std::string_view suffix = ".pth";
        if (name.size() <= prefix.size() + suffix.size() || name.rfind(prefix, 0) != 0 ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        if (digits == kLatestCheckpointId) {
            fixed = entry.path();
            continue;
        }
        std::int64_t step;
        const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), step);
        if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || step < 0) continue;
        if (step > best_step) {
            best_step = step;
            latest = entry.path();
        }
    }
    if (!fixed) return latest;
    if (!latest) return fixed;
    // A later numbered save can follow a run that used the fixed filename.
    const auto fixed_time = fs::last_write_time(*fixed, ec);
    if (ec) return latest;
    const auto numbered_time = fs::last_write_time(*latest, ec);
    return ec || fixed_time >= numbered_time ? fixed : latest;
}

} // namespace

std::optional<fs::path> resume_checkpoint(const fs::path& out_dir, const fs::path& requested,
                                          std::string_view prefix) {
    if (!requested.empty()) return requested;
    return prefix.empty() ? find_latest_s1_checkpoint(out_dir) : find_latest_g_checkpoint(out_dir, prefix);
}

fs::path s2_checkpoint_path(const fs::path& out_dir, std::string_view prefix, std::int64_t step, bool keep_latest) {
    const auto suffix = keep_latest ? std::string(kLatestCheckpointId) : std::to_string(step);
    return out_dir / (std::string(prefix) + suffix + ".pth");
}
} // namespace gsv::train
}
