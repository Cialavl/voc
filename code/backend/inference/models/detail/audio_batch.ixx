export module voc.models.detail.audio_batch;
import std;
export import voc.models.audio_batch;

export extern "C++" {

namespace gsv::train::detail {

struct AudioBatchCancelled {};

inline void check_audio_batch_stop(std::stop_token stop) {
    if (stop.stop_requested()) throw AudioBatchCancelled{};
}

inline std::vector<std::filesystem::path> audio_batch_files(
    const std::vector<std::filesystem::path>& inputs, std::stop_token stop) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    if (inputs.size() == 1 && fs::is_directory(inputs.front())) {
        for (const auto& entry : fs::directory_iterator(inputs.front())) {
            check_audio_batch_stop(stop);
            if (entry.is_regular_file()) files.push_back(entry.path());
        }
        std::ranges::sort(files);
        return files;
    }
    std::set<fs::path> seen;
    for (const auto& input : inputs) {
        check_audio_batch_stop(stop);
        if (!fs::is_regular_file(input)) throw std::invalid_argument("输入路径必须是文件或目录");
        if (seen.insert(fs::canonical(input)).second) files.push_back(input);
    }
    return files;
}

class AudioBatchTargets {
public:
    AudioBatchTargets(const std::vector<std::filesystem::path>& inputs, std::stop_token stop) {
        for (const auto& input : inputs) {
            check_audio_batch_stop(stop);
            inputs_.insert(key(input));
        }
    }

    std::filesystem::path reserve(const std::filesystem::path& target) {
        auto path = target;
        for (int suffix = 2;; ++suffix) {
            const auto normalized = key(path);
            if (inputs_.contains(normalized)) throw std::invalid_argument("输入与输出不能是同一个文件");
            if (outputs_.insert(normalized).second) return path;
            path = target.parent_path() / (target.stem().wstring() + L"_" + std::to_wstring(suffix) + target.extension().wstring());
        }
    }

private:
    static std::wstring key(const std::filesystem::path& path) {
        auto normalized = std::filesystem::weakly_canonical(path).generic_wstring();
#ifdef _WIN32
        std::ranges::transform(normalized, normalized.begin(), [](wchar_t c) { return std::towlower(c); });
#endif
        return normalized;
    }

    std::set<std::wstring> inputs_, outputs_;
};

inline void prepare_audio_batch_output(const std::vector<std::filesystem::path>& inputs,
                                       const std::filesystem::path& output) {
    namespace fs = std::filesystem;
    if (output.empty()) return;
    fs::create_directories(output);
    if (inputs.size() == 1 && fs::is_directory(inputs.front()) && fs::equivalent(inputs.front(), output)) {
        throw std::invalid_argument("输入目录和输出目录不能相同");
    }
}

template<typename Process>
AudioBatchResult process_audio_batch(const std::vector<std::filesystem::path>& files, std::stop_token stop,
                                     const AudioBatchProgressFn& progress, const Process& process) {
    AudioBatchResult result;
    for (const auto& file : files) {
        AudioBatchProgress update{.total = files.size(), .file = file};
        try {
            check_audio_batch_stop(stop);
            process(file, result.outputs);
            ++result.succeeded;
        } catch (const AudioBatchCancelled&) {
            result.cancelled = true;
            return result;
        } catch (const std::exception& error) {
            ++result.failed;
            update.error = error.what();
        }
        update.finished = result.succeeded + result.failed;
        if (progress) progress(update);
    }
    result.cancelled = stop.stop_requested();
    return result;
}

} // namespace gsv::train::detail

}
