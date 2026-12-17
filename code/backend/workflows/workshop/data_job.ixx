export module voc.workflows.workshop.data_job;
import std;
export import gsv.training.annotation;
export import gsv.training.data;
export import voc.audio.batch;
export import voc.tasks.job;
export import voc.workflows.transcription.gsv_asr;

export extern "C++" {

namespace voc {
std::string review_annotations(const std::string& input, const std::string& output, bool in_place,
                               std::stop_token stop, const gsv::train::AnnotationView& view);

struct DataProgress {
    bool running = false, cancelling = false, uvr = false;
    std::size_t finished = 0, total = 0;
    std::string message, last_error, backend;
};

// Each data tool owns one job. The window reads snapshots and never joins a worker.
struct DataJob {
    DataJob();
    ~DataJob();
    DataJob(const DataJob&) = delete;
    DataJob& operator=(const DataJob&) = delete;

    DataProgress snapshot() const;
    std::string take_output();
    // 在窗口装配时注册，任务完成后只投递值消息。
    void notify(std::move_only_function<void() noexcept> signal) { completed_ = std::move(signal); }
    void cancel();
    void fail(std::string message);
    void start(gsv::train::SliceOptions request);
    void start(vocsp::GsvAsrOptions request);
    void start(gsv::train::PrepareDatasetOptions request);
    void start(bool uvr, gsv::train::UvrOptions uvr_request, gsv::train::DenoiseOptions denoise_request);

  private:
    void launch(std::function<void(std::stop_token)> work, bool uvr = false);
    mutable std::mutex mutex_;
    DataProgress status_;
    std::string pending_output_;
    std::move_only_function<void() noexcept> completed_;
    tasks::Job<std::monostate> job_;
};
} // namespace voc

}
