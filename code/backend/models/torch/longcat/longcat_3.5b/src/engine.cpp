import std;
import tvlib.detail;
import tvlib.runtime;
import tvlib.support;
import tvlib.synthesis;

namespace tvlib {
namespace {

Status failed_status(const Events& events, std::string message) {
    Status status;
    status.ok = false;
    status.error = std::move(message);
    detail::report(events, Level::Error, std::string("ERROR: ") + status.error);
    detail::report_stage(events, Stage::Failed);
    return status;
}

Result failed_result(const Events& events, std::string message) {
    Result result;
    result.ok = false;
    result.error = std::move(message);
    detail::report(events, Level::Error, std::string("ERROR: ") + result.error);
    detail::report_stage(events, Stage::Failed);
    return result;
}

// —— 资产身份（审查 R15）——
// 引擎原先只比较目录字符串，外部就地替换 profile.pt / source.txt / 模型权重后会复用旧内容。
// 这里为模型资产和参考资产分别保存文件身份：模型 = 相关文件的相对路径 + 大小 + 修改时间；
// 参考资产 = profile.pt + source.txt 的大小/时间 + 内容摘要（小文件，全量哈希）。
// 服务会话侧还有一份等价实现（voc.inference.longcat.assets，含大文件采样哈希）：
// tvlib 独立构建不链接推理服务模块，故引擎自带一份最小实现。
namespace {
namespace fs = std::filesystem;

struct FileStamp {
    std::string path;
    bool present = false;
    std::uintmax_t size = 0;
    std::int64_t modified_ns = 0;
    std::uint64_t digest = 0;
    bool operator==(const FileStamp&) const = default;
};

using AssetStamp = std::vector<FileStamp>;

std::string u8_text(const fs::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

bool model_extension(const fs::path& path) {
    auto extension = path.extension().u8string();
    std::ranges::transform(extension, extension.begin(),
        [](char8_t ch) { return static_cast<char8_t>(std::tolower(static_cast<unsigned char>(ch))); });
    for (const std::u8string_view allowed : {u8".pt", u8".pth", u8".bin", u8".model", u8".json", u8".txt", u8".blob",
             u8".safetensors", u8".onnx", u8".ckpt", u8".spiece"})
        if (extension == allowed) return true;
    return false;
}

bool in_dit_package(const fs::path& relative) {
    for (const auto& part : relative) {
        const auto name = part.u8string();
        if (name.rfind(u8"dit_lt", 0) != 0) continue;
        if (name.find(u8"_pkg") == std::u8string::npos) continue;
        if (name.find(u8"cuda") != std::u8string::npos) continue;
        return true;
    }
    return false;
}

std::uint64_t fnv1a64(std::span<const std::byte> bytes, std::uint64_t hash) {
    for (const std::byte value : bytes) {
        hash ^= static_cast<std::uint64_t>(std::to_integer<unsigned char>(value));
        hash *= 1099511628211ull;
    }
    return hash;
}

FileStamp stamp_of(const fs::path& path, bool full_content) {
    FileStamp stamp;
    stamp.path = u8_text(path);
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) return stamp;
    stamp.present = true;
    stamp.size = fs::file_size(path, ec);
    if (ec) {
        stamp.present = false;
        stamp.size = 0;
        return stamp;
    }
    if (const auto modified = fs::last_write_time(path, ec); !ec)
        stamp.modified_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(modified.time_since_epoch()).count();
    std::ifstream in(path, std::ios::binary);
    if (!in) return stamp;
    std::vector<std::byte> buffer(64 * 1024);
    std::uint64_t hash = 0xcbf29ce484222325ull;
    constexpr std::uintmax_t kFullHashLimit = 8 * 1024 * 1024;
    if (full_content || stamp.size <= kFullHashLimit) {
        while (in) {
            in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
            const auto read = in.gcount();
            if (read <= 0) break;
            hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(read)), hash);
        }
    } else {
        // 大权重只采样首尾，另把大小混入摘要：识别同路径覆盖/替换，同时避免每次复用时读全量。
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        const auto head = in.gcount();
        if (head > 0)
            hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(head)), hash);
        in.clear();
        in.seekg(-static_cast<std::streamoff>(buffer.size()), std::ios::end);
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        const auto tail = in.gcount();
        if (tail > 0)
            hash = fnv1a64(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(tail)), hash);
        const auto size = static_cast<std::uint64_t>(stamp.size);
        std::array<std::byte, sizeof(size)> size_bytes{};
        for (std::size_t i = 0; i < size_bytes.size(); ++i)
            size_bytes[i] = static_cast<std::byte>((size >> (i * 8)) & 0xFFu);
        hash = fnv1a64(size_bytes, hash);
    }
    stamp.digest = hash;
    return stamp;
}

AssetStamp stamp_models(const std::string& models_dir) {
    AssetStamp stamp;
    if (models_dir.empty()) return stamp;
    const fs::path root = detail::to_path(models_dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec) || ec) return stamp;
    std::vector<std::u8string> relative_paths;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entry_error;
        if (!it->is_regular_file(entry_error) || entry_error) continue;
        const auto relative = it->path().lexically_relative(root);
        if (in_dit_package(relative) || model_extension(relative) ||
            it->path().filename().u8string().find(u8"weights") != std::u8string::npos)
            relative_paths.push_back(relative.generic_u8string());
    }
    std::ranges::sort(relative_paths);
    relative_paths.erase(std::unique(relative_paths.begin(), relative_paths.end()), relative_paths.end());
    for (const auto& relative : relative_paths) {
        const std::string relative_text(relative.begin(), relative.end());
        FileStamp file = stamp_of(root / detail::to_path(relative_text), false);
        file.path = relative_text;
        stamp.push_back(std::move(file));
    }
    return stamp;
}

AssetStamp stamp_voice(const std::string& voice_dir) {
    AssetStamp stamp;
    if (voice_dir.empty()) return stamp;
    const fs::path dir = detail::to_path(voice_dir);
    for (const char* name : {"profile.pt", "source.txt"}) {
        FileStamp file = stamp_of(dir / name, true);
        file.path = name;
        stamp.push_back(std::move(file));
    }
    std::ranges::sort(stamp, {}, &FileStamp::path);
    return stamp;
}
} // namespace

} // namespace

struct Engine::Impl {
    std::unique_ptr<detail::Backend> backend;
    std::string models_dir;
    std::string encoder = "vae_encoder.pt";
    std::string voice_dir;
    bool voice_ready = false;
    AssetStamp models_stamp;   // 加载成功时的模型资产身份
    AssetStamp voice_stamp;    // 编码参考音时的参考资产身份

    bool models_match(const std::string& models, const std::string& enc) const {
        return backend != nullptr && models_dir == models && encoder == enc && models_stamp == stamp_models(models);
    }
    bool voice_match(const std::string& voice) const {
        return voice_ready && voice_dir == voice && voice_stamp == stamp_voice(voice);
    }

    void drop() {
        backend.reset();
        models_dir.clear();
        encoder = "vae_encoder.pt";
        voice_dir.clear();
        voice_ready = false;
        models_stamp.clear();
        voice_stamp.clear();
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Status Engine::load(const std::string& models_dir, const std::string& voice_dir, const Events& events,
                    std::stop_token stop, const std::string& encoder) {
    Status status;
    try {
        if (!detail::is_directory(models_dir))
            throw std::runtime_error("模型目录不存在：" + models_dir);
        if (!detail::is_directory(voice_dir))
            throw std::runtime_error("音色目录不存在：" + voice_dir);

        // —— 模型：只在 models_dir / encoder 变化时重载 ——
        const auto models_before = stamp_models(models_dir);
        const auto voice_before = stamp_voice(voice_dir);
        if (!impl_->backend || impl_->models_dir != models_dir || impl_->encoder != encoder ||
            impl_->models_stamp != models_before) {
            impl_->drop();   // 先丢掉旧的，避免两份权重同时驻留
            auto backend = detail::make_backend();
            backend->load_models(models_dir, encoder, events, stop);
            impl_->backend = std::move(backend);
            impl_->models_dir = models_dir;
            impl_->encoder = encoder;
            impl_->models_stamp = models_before;
        }
        if (stop.stop_requested()) {
            status.cancelled = true;
            status.error = "已取消";
            detail::report_stage(events, Stage::Cancelled);
            return status;
        }

        // —— 音色：只在 voice_dir 变化时重新编码参考音 ——
        if (!impl_->voice_ready || impl_->voice_dir != voice_dir || impl_->voice_stamp != voice_before) {
            impl_->backend->load_voice(voice_dir, events, stop);
            impl_->voice_dir = voice_dir;
            impl_->voice_ready = true;
            impl_->voice_stamp = voice_before;
        }
        if (stop.stop_requested()) {
            status.cancelled = true;
            status.error = "已取消";
            detail::report_stage(events, Stage::Cancelled);
            return status;
        }

        if (models_before != stamp_models(models_dir) || voice_before != stamp_voice(voice_dir))
            throw std::runtime_error("加载期间模型或音色已变化，请重新加载");
        status.ok = true;
        detail::report_stage(events, Stage::Idle);
    } catch (const std::exception& e) {
        impl_->drop();   // 半加载状态不可用，整体回退
        return failed_status(events, e.what());
    } catch (...) {
        impl_->drop();
        return failed_status(events, "未知异常");
    }
    return status;
}

Result Engine::generate(const Request& req, const Events& events, std::stop_token stop) {
    if (!impl_->models_match(req.models_dir, req.encoder) || !impl_->voice_match(req.voice_dir))
        return failed_result(events, "模型或音色未加载（或与请求不一致），请先调用 Engine::load()");
    return detail::run(*impl_->backend, req, events, stop);
}

Result Engine::synthesize(const Request& req, const Events& events, std::stop_token stop) {
    if (!impl_->models_match(req.models_dir, req.encoder) || !impl_->voice_match(req.voice_dir)) {
        const auto status = load(req.models_dir, req.voice_dir, events, stop, req.encoder);
        if (!status.ok) {
            Result result;
            result.ok = false;
            result.cancelled = status.cancelled;
            result.error = status.error;
            return result;
        }
    }
    return detail::run(*impl_->backend, req, events, stop);
}

void Engine::unload() { impl_->drop(); }

bool Engine::loaded() const { return impl_->backend != nullptr; }

bool Engine::has_voice() const { return impl_->voice_ready; }

bool Engine::matches(const Request& req) const {
    return impl_->models_match(req.models_dir, req.encoder) && impl_->voice_match(req.voice_dir);
}

std::string Engine::models_dir() const { return impl_->models_dir; }

std::string Engine::voice_dir() const { return impl_->voice_dir; }

} // namespace tvlib
