export module voc.workflows.enhancement.separation_job;
import std;
export import voc.inference.service.rvc;
export import voc.tasks.job;

export extern "C++" {

namespace voc {

SeparationResult run_separation(const SeparationRequest& request, std::stop_token stop,
    const std::function<void(SeparationProgress)>& progress);

// R16：任务的稳定身份（纯规则，不触碰文件系统内容，只做路径规范化/排序/去重）。
// - generation 由 SeparationJob 在每次 start() 时递增，0 = 未运行过；
// - input_key 是本次输入集合（单文件 + 多选目录）规范化后的稳定标识，顺序无关；
// - model_key 是预设 id 或「权重 + 配置」规范化后的稳定标识；
// - source 是面向界面的来源摘要（输入标签 + 模型标签），用于「上次任务 · 来源」提示。
struct SeparationTaskIdentity {
    std::uint64_t generation = 0;
    std::string input_key;
    std::string model_key;
    std::string source;

    bool empty() const { return generation == 0 && input_key.empty() && model_key.empty(); }
};

SeparationTaskIdentity separation_task_identity(const SeparationRequest& request);

struct SeparationStatus {
    bool running = false;
    float progress = 0.0f;
    std::string message, error;
    // R16：状态携带任务身份，避免「完成 A 后切到 B 仍看到 A 的完成/错误」。
    std::uint64_t generation = 0;   // 请求代次（每次 start() 递增；0 = 本进程未运行过）
    std::string input_set;          // 输入集合稳定身份（见 separation_task_identity）
    std::string model_identity;     // 模型/预设稳定身份
    std::string source;             // 展示用来源（如「2 个文件 · preset:xxx」）
    int outputs = 0;                // 本任务已处理的文件数（完成/失败时来自 SeparationResult）
};

// 当前状态是否仍对应该身份（代次 + 输入集合 + 模型都相同）。界面据此区分
// 「当前选择的任务状态」与「上一次任务」，避免切换模型/目录后误读旧结果。
bool separation_status_matches(const SeparationStatus& status, const SeparationTaskIdentity& identity);

struct SeparationJob {
    SeparationJob();
    ~SeparationJob();
    SeparationJob(const SeparationJob&) = delete;
    SeparationJob& operator=(const SeparationJob&) = delete;

    static std::span<const SeparationPreset> presets();
    void start(SeparationRequest request);
    void cancel();
    SeparationStatus snapshot() const;

private:
    mutable std::mutex mutex_;
    SeparationStatus status_;
    std::uint64_t generation_ = 0;
    tasks::Job<std::monostate> job_;
};

} // namespace voc

}
