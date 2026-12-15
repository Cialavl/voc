import std;
import voc.tasks.job;
import voc.inference.service.whisper.asr_cache;
import voc.inference.service.runtime;
import voc.models.whisper.common.types;

namespace {
void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

template<class Predicate>
bool wait_until(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return predicate();
}

void check_success_progress_and_consume() {
    using namespace voc::tasks;
    Job<int> job;
    auto saved_context = std::make_shared<std::optional<JobContext>>();
    std::promise<void> finish;
    auto finish_future = finish.get_future().share();
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    require(job.start([&, saved_context](JobContext context) {
        saved_context->emplace(context);
        context.report(0.25, "loading");
        entered.set_value();
        finish_future.wait();
        context.report(0.5, "working");
        context.report(2.0, "clamped");
        context.report(std::numeric_limits<double>::quiet_NaN(), "invalid");
        return 42;
    }), "start should accept work");
    require(entered_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "work did not start");
    require(!job.start([](JobContext) { return 1; }), "second active start should be refused");
    finish.set_value();
    require(wait_until([&] { return job.snapshot().status == JobStatus::Succeeded; }), "job did not succeed");
    const auto snapshot = job.snapshot();
    require(snapshot.progress.fraction == 1.0 && snapshot.progress.stage.empty(), "terminal progress not normalized");
    (*saved_context)->report(0.2, "late");
    require(job.snapshot().progress.fraction == 1.0 && job.snapshot().progress.stage.empty(),
            "late progress callback changed a finished job");
    auto value = job.take_result();
    require(value && *value == 42, "result missing");
    require(!job.take_result(), "result consumed twice");
    require(job.start([](JobContext context) {
        context.report(std::numeric_limits<double>::quiet_NaN(), "invalid");
        return 7;
    }), "slot should be reusable");
    require(wait_until([&] { return job.snapshot().status == JobStatus::Succeeded; }), "reused job did not succeed");
    require(job.take_result() == std::optional<int>{7}, "wrong reused result");
}

void check_cancellation_and_failure() {
    using namespace voc::tasks;
    Job<int> job;
    std::atomic<bool> started{false};
    require(job.start([&](JobContext context) -> int {
        started.store(true);
        while (!context.stop.stop_requested())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        context.report(0.5, "ignored");
        throw std::runtime_error("cooperative stop");
    }), "cancel work did not start");
    require(wait_until([&] { return started.load(); }), "cancel work not entered");
    job.cancel();
    require(wait_until([&] { return job.snapshot().status == JobStatus::Cancelled; }), "job not marked cancelled");
    require(!job.take_result(), "cancelled job exposed a value");
    require(job.snapshot().error.empty(), "cancellation should not surface worker exception as failure");
    require(job.start([](JobContext context) { return context.stop.stop_requested() ? -1 : 11; }),
            "slot did not restart after cancellation");
    require(wait_until([&] { return job.snapshot().status == JobStatus::Succeeded; }), "post-cancel run failed");
    require(job.take_result() == std::optional<int>{11}, "old cancellation leaked into a newer run");

    require(job.start([&](JobContext context) -> int {
        context.report(0.5, "half");
        job.cancel();
        while (!context.stop.stop_requested())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return 5;
    }), "in-flight cancellation setup failed");
    require(wait_until([&] { return job.snapshot().status == JobStatus::Cancelled; }), "value not discarded on cancel");
    require(!job.take_result(), "cancelled result exposed");

    require(job.start([](JobContext) -> int { throw std::runtime_error("boom"); }), "failure job did not start");
    require(wait_until([&] { return job.snapshot().status == JobStatus::Failed; }), "job not marked failed");
    require(job.snapshot().error == "boom", "failure message lost");
    require(!job.take_result(), "failed job exposed a value");
    require(job.start([](JobContext) { return 9; }), "slot should recover after failure");
    require(wait_until([&] { return job.snapshot().status == JobStatus::Succeeded; }), "recovery job failed");
    require(job.take_result() == std::optional<int>{9}, "recovery result wrong");
}
}

void check_concurrent_cancel_and_destructor() {
    using namespace voc::tasks;
    for (int round = 0; round < 300; ++round) {
        Job<int> job;
        std::atomic<bool> go{false};
        std::thread canceller([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            job.cancel();
        });
        go.store(true, std::memory_order_release);
        require(job.start([](JobContext context) { return context.stop.stop_requested() ? -1 : 17; }),
                "racing start failed");
        canceller.join();
        require(wait_until([&] {
            const auto status = job.snapshot().status;
            return status == JobStatus::Succeeded || status == JobStatus::Cancelled || status == JobStatus::Failed;
        }), "racing job did not reach a terminal state");
        require(!job.running(), "racing job still Running/Cancelling after terminal state");
        if (job.snapshot().status == JobStatus::Succeeded)
            require(job.take_result() == std::optional<int>{17}, "succeeding racing job lost its value");
        else
            require(job.snapshot().status == JobStatus::Cancelled, "racing job failed unexpectedly");
        require(job.start([](JobContext context) { return context.stop.stop_requested() ? -1 : 23; }),
                "reuse after racing cancel failed");
        require(wait_until([&] { return job.snapshot().status == JobStatus::Succeeded; }),
                "new generation inherited cancellation");
        require(job.take_result() == std::optional<int>{23}, "new generation value was poisoned");
    }
    std::atomic<bool> entered{false};
    std::atomic<bool> observed_stop{false};
    {
        Job<int> job;
        require(job.start([&](JobContext context) {
            entered.store(true);
            while (!context.stop.stop_requested())
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            observed_stop.store(true);
            return 0;
        }), "destructor test job did not start");
        require(wait_until([&] { return entered.load(); }), "destructor test work not entered");
    }
    require(observed_stop.load(), "Job destructor did not cancel and join its worker");
}

void check_asr_cache_directory_identity() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() /
        ("voc-refactor-asr-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code error; fs::remove_all(path, error); }
    } cleanup{root};
    const auto model = root / "ct2-model";
    const auto nested = model / "tokenizer" / "vocab.json";
    fs::create_directories(nested.parent_path());
    std::ofstream(model / "model.bin", std::ios::binary) << "weights";
    std::ofstream(nested, std::ios::binary) << "a b c";
    const auto path = [](const fs::path& value) {
        const auto text = value.u8string();
        return std::string(reinterpret_cast<const char*>(text.data()), text.size());
    };
    const std::vector<float> audio{0.25F, -0.5F, 0.125F};
    voc::whisper::WhisperDecodeOptions decode;
    const auto key = [&] {
        return voc::vocsp::asr_cache_key(audio, path(model), "zh", "ct2-cpu", decode);
    };
    const auto original = key();
    require(!original.empty(), "CT2 model directory did not produce a cache key");
    require(original == key(), "unchanged CT2 directory missed its cache");
    require(original.starts_with("v5-"), "cache key format version missing");
    auto modified = fs::last_write_time(nested);
    std::ofstream(nested, std::ios::binary | std::ios::trunc) << "a b d";
    fs::last_write_time(nested, modified + std::chrono::seconds(2));
    require(original != key(), "nested CT2 tokenizer change reused cache");
    const auto current = key();
    decode.beam_size = 4;
    require(current != key(), "decode option change reused cache");
    const auto cache_dir = root / "cache";
    voc::whisper::AsrResult saved;
    saved.seconds = 0.5;
    saved.language = "zh";
    saved.text = "测试";
    saved.tokens.push_back({"测", 0.1, 0.2});
    require(voc::vocsp::save_asr_cache(path(cache_dir), current, saved), "cache save failed");
    voc::whisper::AsrResult loaded;
    require(voc::vocsp::load_asr_cache(path(cache_dir), current, loaded), "cache load failed");
    require(loaded.text == saved.text && loaded.tokens.size() == 1, "cache round trip changed data");
    require(voc::vocsp::asr_cache_key(audio, path(root / "missing"), "zh", "ct2-cpu", {}).empty(),
            "missing model produced a cache key");

    // Empty directories are not valid CTranslate2 models; never hand out a key
    // that would let an empty/corrupt model directory alias a real cache entry.
    fs::create_directories(root / "empty-model");
    require(voc::vocsp::asr_cache_key(audio, path(root / "empty-model"), "zh", "ct2-cpu", {}).empty(),
            "empty model directory produced a cache key");

    // Adding, removing or renaming any regular file changes the fingerprint.
    const auto before_add = key();
    std::ofstream(model / "config.json", std::ios::binary) << "{}";
    require(before_add != key(), "new CT2 model file reused cache");
    const auto with_extra = key();
    fs::remove(model / "config.json");
    require(with_extra != key(), "removed CT2 model file reused cache");

    // A legacy v3 cache file coexists untouched with v4 entries and cannot be
    // loaded through an empty key (callers treat an empty key as cache disabled).
    std::ofstream(cache_dir / "v3-legacy.asr", std::ios::binary) << "legacy-v3-payload";
    require(!voc::vocsp::load_asr_cache(path(cache_dir), "", loaded), "empty cache key loaded a file");
    require(!voc::vocsp::save_asr_cache(path(cache_dir), "", saved), "empty cache key wrote a file");
    require(fs::exists(cache_dir / "v3-legacy.asr"), "legacy v3 cache file was removed");
    require(fs::exists(cache_dir / (current + ".asr")), "v5 cache entry disappeared during coexistence check");

    // A valid v4 file whose payload was modified must fail its checksum.
    const auto tampered_path = cache_dir / (current + ".asr");
    {
        std::ifstream input(tampered_path, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        input.close();
        require(!content.empty(), "saved cache fixture missing");
        content.back() = content.back() == 'X' ? 'Y' : 'X';
        std::ofstream output(tampered_path, std::ios::binary | std::ios::trunc);
        output << content;
    }
    require(!voc::vocsp::load_asr_cache(path(cache_dir), current, loaded), "tampered v5 cache payload was accepted");

    // Replacing model bytes in place with identical length and a restored mtime
    // leaves OS file identity/size/mtime unchanged; the content fingerprint must
    // still invalidate the key.
    {
        const auto forged = root / "ct2-forged";
        fs::create_directories(forged);
        const auto weight = forged / "model.bin";
        std::ofstream(weight, std::ios::binary) << std::string(4096, 'A');
        const auto saved_time = fs::last_write_time(weight);
        const auto before_forgery = voc::vocsp::asr_cache_key(audio, path(forged), "zh", "ct2-cpu", {});
        require(before_forgery.starts_with("v5-"), "forged-content fixture had no key");
        {
            std::ofstream out(weight, std::ios::binary | std::ios::trunc);
            out << std::string(2048, 'A') << std::string(2048, 'B');
        }
        fs::last_write_time(weight, saved_time);
        const auto after_forgery = voc::vocsp::asr_cache_key(audio, path(forged), "zh", "ct2-cpu", {});
        require(before_forgery != after_forgery, "same-size/same-mtime content replacement reused cache");
        fs::remove(weight);
        require(voc::vocsp::asr_cache_key(audio, path(forged), "zh", "ct2-cpu", {}).empty(),
                "directory without regular files produced a cache key");
    }

#ifdef VOC_REPO_ROOT
    // Optional real-weight regression: metadata-only fingerprinting over the
    // installed CT2 directory and GGML file must be stable, fast and v4-tagged.
    const fs::path repo = fs::path(VOC_REPO_ROOT);
    const fs::path real_ct2 = repo / "models" / "asr" / "whisper" / "ct2" / "medium.en";
    const fs::path real_ggml = repo / "models" / "asr" / "whisper" / "ggml-large-v3.bin";
    if (fs::is_directory(real_ct2)) {
        const auto started = std::chrono::steady_clock::now();
        const auto real_key = voc::vocsp::asr_cache_key(audio, path(real_ct2), "en", "ct2-cpu", decode);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
        require(real_key.starts_with("v5-") && real_key == voc::vocsp::asr_cache_key(audio, path(real_ct2), "en", "ct2-cpu", decode),
                "real CT2 medium.en directory did not produce a stable v5 key");
        require(elapsed_ms < 5000, "real CT2 fingerprint took unexpectedly long");
        auto changed_device = voc::whisper::WhisperDecodeOptions{};
        changed_device.num_threads += 1;
        require(real_key != voc::vocsp::asr_cache_key(audio, path(real_ct2), "en", "ct2-cpu", changed_device),
                "real CT2 key ignored num_threads");
    }
    if (fs::is_regular_file(real_ggml)) {
        const auto real_key = voc::vocsp::asr_cache_key(audio, path(real_ggml), "en", "ggml-cuda", decode);
        require(real_key.starts_with("v5-") && real_key == voc::vocsp::asr_cache_key(audio, path(real_ggml), "en", "ggml-cuda", decode),
                "real GGML weight file did not produce a stable v5 key");
    }
#endif
}

void check_loader_diagnostics() {
    using namespace voc::inference;
    auto missing = voc::gpu::RuntimeLibrary::open_engine(static_cast<VocInferenceBackend>(999));
    require(!missing, "unknown backend id should not open a module");
    const auto diagnostic = voc::gpu::last_load_diagnostic();
    require(diagnostic.kind == LoadFailure::UnknownBackend, "unknown backend diagnostic lost");
    require(describe(diagnostic) == "unknown-backend", "load diagnostic description differs");
    require(load_failure_name(LoadFailure::ModuleLoadFailed) == "module-load-failed", "failure name wrong");
    require(!static_cast<bool>(LoadDiagnostic{}), "empty diagnostic reported a failure");
}

int main() {
    try {
        check_success_progress_and_consume();
        check_cancellation_and_failure();
        check_concurrent_cancel_and_destructor();
        check_asr_cache_directory_identity();
        check_loader_diagnostics();
        std::println("backend.refactor job checks passed");
        return 0;
    } catch (const std::exception& error) {
        std::println(std::cerr, "backend.refactor failed: {}", error.what());
        return 1;
    }
}
