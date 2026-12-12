module;
#include <ATen/ops/empty.h>

module tvlib.longcat.dit;
import std;
import tvlib.detail;
import tvlib.support;

extern "C++" {
namespace tvlib::detail {
namespace fs = std::filesystem;
namespace {
using Clock = std::chrono::high_resolution_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count() / 1000.0;
}

// fs::path::string() 返回 ANSI/GBK；日志统一 UTF-8
std::string u8path(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

// AOT 包内文件名是哈希，须搜索权重 blob（静态模型运行时仍从模型包读 13.5GB 权重）
void find_weights_blob(const fs::path& package_dir, fs::path& blob) {
    for (const auto& entry : fs::recursive_directory_iterator(package_dir)) {
        const auto ext = entry.path().extension();
        if (ext == ".blob" || entry.path().filename().string().find("weights") != std::string::npos) {
            if (fs::file_size(entry.path()) > 100 * 1024 * 1024) blob = entry.path();
        }
    }
}

}

ModelPackage find_dit_package(const std::string& models_dir, const Events& events) {
    ModelPackage best;
    int count = 0;
    for (const auto& entry : fs::directory_iterator(to_path(models_dir))) {
        if (!entry.is_directory()) continue;
        const auto name = entry.path().filename().string();
        if (name.rfind("dit_lt", 0) != 0 || name.find("_pkg") == std::string::npos) continue;
        if (name.find("cuda") != std::string::npos) continue;
        ++count;
        if (fs::exists(entry.path() / "shape.txt")) {
            std::ifstream f(entry.path() / "shape.txt");
            std::int64_t lt = 128, tl = 128;
            if (f >> lt >> tl && best.dir.empty()) {
                best.dir = u8path(entry.path());
                best.latent_frames = lt;
                best.text_tokens = tl;
            }
        }
        if (best.dir.empty()) best.dir = u8path(entry.path());
    }
    if (best.dir.empty()) throw std::runtime_error("模型目录下没有 dit_lt*_pkg：" + models_dir);
    if (count > 1)
        report(events, Level::Warning, std::format("  [warn] 发现 {} 个 AOT 包，使用 {}", count, best.dir));
    return best;
}

DitRunner::DitRunner(const ModelPackage& package, const Events& events) {
    const fs::path pkg = to_path(package.dir);
    fs::path blob;
    find_weights_blob(pkg, blob);

    // 内编静态模型尺寸固定：包与编译时的 LT/TL 必须一致
    if (package.latent_frames != kStaticAotiLatentFrames || package.text_tokens != kStaticAotiTextTokens)
        throw std::runtime_error(std::format(
            "模型包尺寸不支持：包内 shape.txt 为 LT={} TL={}，本程序内编的静态模型是 LT={} TL={}；"
            "请改用对应尺寸的导出包，或按 dit/aoti_static/README.md 重新生成静态源码并重编",
            package.latent_frames, package.text_tokens, kStaticAotiLatentFrames, kStaticAotiTextTokens));
    if (blob.empty()) throw std::runtime_error("AOT 包里没找到权重文件（*_weights.blob）：" + package.dir);

    const auto started = Clock::now();
    runner_ = std::make_unique<AotiStaticRunner>(u8path(blob));
    use_8_args_ = runner_->num_inputs() == 8;
    report(events, Level::Info,
           std::format("  [aoti static] 内编模型就绪（{} 输入 / {} 输出，{} 内核，无需 torch_cpu.dll，{:.1f}s）",
                       runner_->num_inputs(), runner_->num_outputs(),
                       runner_->isa_name(), ms_since(started) / 1000.0));
}

at::Tensor DitRunner::predict(const at::Tensor& latent, const at::Tensor& embedding, const at::Tensor& text_length,
                              const at::Tensor& time, const at::Tensor& generation_mask, const at::Tensor& text_mask,
                              const at::Tensor& context) {
    std::vector<at::Tensor> args{latent, embedding, text_length, time, generation_mask, text_mask};
    if (use_8_args_) args.push_back(at::empty({0}));
    args.push_back(context);
    return runner_->run(args)[0];
}
}
}
