import std;
import voc.audio.batch;
import voc.audio.batch.detail;
// Legacy module names must stay importable while the GUI is frozen and other callers migrate.
import voc.models.audio_batch;
import voc.models.detail.audio_batch;

namespace {
namespace fs = std::filesystem;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void touch(const fs::path& path) {
    std::ofstream stream(path, std::ios::binary);
    stream.put('\0');
    if (!stream) throw std::runtime_error("cannot create audio batch fixture file");
}

struct TempDirectory {
    fs::path root;
    TempDirectory() {
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("voc-audio-batch-checks-" + std::to_string(tick));
        if (!fs::create_directory(root)) throw std::runtime_error("audio batch fixture already exists");
    }
    ~TempDirectory() {
        std::error_code ignored;
        // Remove only the uniquely named directory created above under the system temp directory.
        fs::remove_all(root, ignored);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
};

void check_public_contract() {
    // Reachable through both voc.audio.batch and the legacy voc.models.audio_batch re-export.
    gsv::train::UvrOptions uvr;
    require(uvr.device == "cpu" && uvr.format == "flac" && uvr.bitrate == 192 && uvr.aggression == 10 &&
            uvr.inputs.empty() && uvr.output.empty() && uvr.config.empty() && uvr.preset.empty(),
            "UvrOptions defaults changed");
    gsv::train::DenoiseOptions denoise;
    require(denoise.device == "cpu" && denoise.inputs.empty() && denoise.output.empty() && denoise.weights.empty(),
            "DenoiseOptions defaults changed");
    gsv::train::AudioBatchResult result;
    require(!result.cancelled && result.succeeded == 0 && result.failed == 0 && result.outputs == 0,
            "AudioBatchResult defaults changed");
    gsv::train::AudioBatchProgress progress;
    require(progress.finished == 0 && progress.total == 0 && progress.file.empty() && progress.error.empty(),
            "AudioBatchProgress defaults changed");
    gsv::train::AudioBatchProgressFn callback = [](const gsv::train::AudioBatchProgress&) {};
    callback(progress);
    // Reachable through both voc.audio.batch.detail and voc.models.detail.audio_batch.
    std::stop_source stop;
    stop.request_stop();
    bool cancelled = false;
    try {
        gsv::train::detail::check_audio_batch_stop(stop.get_token());
    } catch (const gsv::train::detail::AudioBatchCancelled&) {
        cancelled = true;
    }
    require(cancelled, "stop check through legacy detail module did not throw");
}

void check_file_discovery(const fs::path& root) {
    using namespace gsv::train::detail;
    const auto input_dir = root / "input";
    fs::create_directories(input_dir / "nested");
    const auto a = input_dir / "a.wav";
    const auto b = input_dir / "b.flac";
    touch(a);
    touch(b);
    const auto directory_files = audio_batch_files({input_dir}, {});
    require(directory_files.size() == 2 && directory_files[0] == a && directory_files[1] == b,
            "directory inputs are not sorted regular files");
    const auto explicit_files = audio_batch_files({b, a, b}, {});
    require(explicit_files.size() == 2 && explicit_files[0] == b && explicit_files[1] == a,
            "explicit inputs were not deduplicated in input order");
    bool missing_rejected = false;
    try {
        (void)audio_batch_files({input_dir / "missing.wav"}, {});
    } catch (const std::invalid_argument&) {
        missing_rejected = true;
    }
    require(missing_rejected, "missing explicit input was not rejected");
    std::stop_source stop;
    stop.request_stop();
    bool cancelled = false;
    try {
        (void)audio_batch_files({input_dir}, stop.get_token());
    } catch (const AudioBatchCancelled&) {
        cancelled = true;
    }
    require(cancelled, "cancelled discovery did not stop");
}

void check_targets_and_output(const fs::path& root) {
    using namespace gsv::train::detail;
    const auto input = root / "input" / "a.wav";
    const auto outputs = root / "outputs";
    fs::create_directories(outputs);
    AudioBatchTargets targets({input}, {});
    const auto target = outputs / "track.wav";
    require(targets.reserve(target) == target, "first reserved target was renamed");
    require(targets.reserve(target) == outputs / "track_2.wav", "duplicate target suffix is wrong");
    require(targets.reserve(target) == outputs / "track_3.wav", "third target suffix is wrong");
    bool reused_input_rejected = false;
    try {
        (void)targets.reserve(input);
    } catch (const std::invalid_argument&) {
        reused_input_rejected = true;
    }
    require(reused_input_rejected, "input reused as output was not rejected");
    const auto input_dir = root / "input";
    prepare_audio_batch_output({input_dir}, {});
    const auto created = root / "nested" / "deep" / "output";
    prepare_audio_batch_output({input_dir}, created);
    require(fs::is_directory(created), "batch output directory was not created");
    bool same_directory_rejected = false;
    try {
        prepare_audio_batch_output({input_dir}, input_dir);
    } catch (const std::invalid_argument&) {
        same_directory_rejected = true;
    }
    require(same_directory_rejected, "same input/output directory was not rejected");
}

void check_batch_processing() {
    using namespace gsv::train;
    const std::vector<fs::path> files{"one.wav", "two.wav", "three.wav"};
    std::vector<AudioBatchProgress> events;
    const AudioBatchProgressFn record = [&events](const AudioBatchProgress& event) { events.push_back(event); };
    const auto success = detail::process_audio_batch(files, {}, record, [](const fs::path&, std::size_t& outputs) {
        ++outputs;
    });
    require(success.succeeded == 3 && success.failed == 0 && success.outputs == 3 && !success.cancelled,
            "successful batch result is wrong");
    require(events.size() == 3, "successful batch progress count is wrong");
    for (std::size_t i = 0; i < events.size(); ++i) {
        require(events[i].finished == i + 1 && events[i].total == files.size() && events[i].file == files[i] &&
                events[i].error.empty(),
                "successful batch progress payload is wrong");
    }
    events.clear();
    const auto mixed = detail::process_audio_batch(files, {}, record, [](const fs::path& file, std::size_t& outputs) {
        if (file.filename() == "two.wav") throw std::runtime_error("decode failed");
        ++outputs;
    });
    require(mixed.succeeded == 2 && mixed.failed == 1 && mixed.outputs == 2 && !mixed.cancelled,
            "mixed batch result is wrong");
    require(events.size() == 3 && events[0].finished == 1 && events[0].error.empty() &&
            events[1].finished == 2 && events[1].error == "decode failed" &&
            events[2].finished == 3 && events[2].error.empty(),
            "per-file failure progress was not preserved");
    events.clear();
    std::stop_source stop;
    const auto cancelled = detail::process_audio_batch(files, stop.get_token(),
        [&events, &stop](const AudioBatchProgress& event) {
            events.push_back(event);
            stop.request_stop();
        },
        [](const fs::path&, std::size_t& outputs) { ++outputs; });
    require(cancelled.cancelled && cancelled.succeeded == 1 && cancelled.failed == 0 && cancelled.outputs == 1,
            "cancellation after the first file is wrong");
    require(events.size() == 1 && events[0].finished == 1 && events[0].total == 3,
            "cancelled batch reported extra progress");
    events.clear();
    const auto direct_cancel = detail::process_audio_batch(files, {}, record,
        [](const fs::path&, std::size_t&) { throw detail::AudioBatchCancelled{}; });
    require(direct_cancel.cancelled && direct_cancel.succeeded == 0 && direct_cancel.failed == 0 &&
            direct_cancel.outputs == 0 && events.empty(),
            "processor-thrown cancellation is wrong");
    const auto empty = detail::process_audio_batch({}, {}, record, [](const fs::path&, std::size_t&) {
        throw std::runtime_error("empty batch must not process files");
    });
    require(!empty.cancelled && empty.succeeded == 0 && empty.failed == 0 && empty.outputs == 0,
            "empty batch result is wrong");
}
}

int main() {
    try {
        check_public_contract();
        TempDirectory temp;
        check_file_discovery(temp.root);
        check_targets_and_output(temp.root);
        check_batch_processing();
        std::println("backend.audio_batch checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.audio_batch failed: {}", error.what());
        return 1;
    }
}
