#include "pymss_runtime.hpp"
#include "detail/pymss_wire.hpp"
#include <bit>

namespace rvc::models {
using namespace pymss_wire;
namespace {
Message next(io::NativeProcess &pipe) {
    Message msg;
    pipe.receive(&msg, sizeof(msg));
    if (msg.tag == Tag::error) {
        if (msg.size < 0 || msg.size > 65536)
            throw std::runtime_error("Invalid PyMSS error reply");
        std::string error(static_cast<size_t>(msg.size), '\0');
        pipe.receive(error.data(), error.size());
        throw std::runtime_error(error);
    }
    return msg;
}
std::wstring quoted_path(const std::filesystem::path &path) {
    return L"\"" + (path.empty() ? std::wstring{} : std::filesystem::absolute(path).wstring()) + L"\"";
}
} // namespace
std::filesystem::path PymssRuntime::executable() {
    std::wstring name(32768, L'\0');
    const auto n = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
    if (!n || n == name.size())
        return {};
    name.resize(n);
    return std::filesystem::path(name).parent_path() / L"pymss-runtime" / L"rvc_pymss_runtime.exe";
}
PymssRuntime::PymssRuntime(std::filesystem::path exe, const std::filesystem::path &weights,
                           const std::filesystem::path &config, const torch::Device &device,
                           const RoformerOptions &options, bool legacy)
    : exe_(std::move(exe)), settings_(torch::pickle_save(settings(options,legacy))) {
    const std::string device_name = device.str();
    arguments_ = quoted_path(weights) + L" " + quoted_path(config) + L" " +
                 std::wstring(device_name.begin(), device_name.end());
    start();
}
void PymssRuntime::start() {
    auto pipe = std::make_unique<io::NativeProcess>(exe_, arguments_);
    const Message init{Tag::settings, static_cast<int64_t>(settings_.size())};
    pipe->send(&init, sizeof(init));
    pipe->send(settings_.data(), settings_.size());
    const auto msg = next(*pipe);
    if (msg.tag != Tag::model || msg.size <= 0 || msg.size > 1048576)
        throw std::runtime_error("Invalid PyMSS model metadata");
    std::vector<char> bytes(static_cast<size_t>(msg.size));
    pipe->receive(bytes.data(), bytes.size());
    const auto data = torch::pickle_load(bytes).toTuple();
    const auto rate = data->elements()[0].toInt();
    std::vector<std::string> stems;
    for (const auto &name : data->elements()[1].toListRef())
        stems.emplace_back(name.toStringRef());
    if (rate <= 0 || stems.empty() || (rate_ && (rate_ != rate || stems_ != stems)))
        throw std::runtime_error("Unexpected PyMSS model metadata");
    rate_ = static_cast<int>(rate);
    stems_ = std::move(stems);
    process_ = std::move(pipe);
}
std::vector<RoformerStem> PymssRuntime::separate(const torch::Tensor &input, std::stop_token stop,
                                                 const std::function<void(float)> &progress) {
    std::lock_guard lock(mutex_);
    if (stop.stop_requested())
        return {};
    auto samples = input.to(at::kCPU, at::kFloat).contiguous();
    if (samples.dim() != 2 || samples.size(0) < 1 || samples.size(0) > 2 || !samples.size(1))
        throw std::invalid_argument("Expected mono or stereo PyMSS input");
    try {
        if (!process_)
            start();
        std::optional<std::stop_callback<std::function<void()>>> cancel;
        cancel.emplace(stop, [this] { process_->terminate(); });
        const Message req{Tag::waveform, samples.size(1)};
        const auto channels = samples.size(0);
        process_->send(&req, sizeof(req));
        process_->send(&channels, sizeof(channels));
        process_->send(samples.data_ptr(), samples.nbytes());
        std::vector<RoformerStem> tracks;
        for (;;) {
            const auto msg = next(*process_);
            if (msg.tag == Tag::finished && !tracks.empty() && msg.size == tracks.size()) {
                cancel.reset();
                if (stop.stop_requested()) {
                    process_.reset();
                    return {};
                }
                return tracks;
            }
            if (msg.tag == Tag::progress) {
                if (progress)
                    progress(static_cast<float>(std::bit_cast<double>(msg.size)));
                continue;
            }
            if (msg.tag != Tag::stem || msg.size < 1 || msg.size > 2 || tracks.size() >= stems_.size())
                throw std::runtime_error("Invalid PyMSS stem");
            int64_t len = 0;
            process_->receive(&len, sizeof(len));
            if (len < 1 || len > 65536)
                throw std::runtime_error("Invalid PyMSS stem name");
            std::string name(static_cast<size_t>(len), '\0');
            process_->receive(name.data(), name.size());
            auto pcm = torch::empty({msg.size, req.size}, at::kFloat);
            process_->receive(pcm.data_ptr(), pcm.nbytes());
            tracks.push_back({std::move(name), std::move(pcm)});
        }
    } catch (...) {
        process_.reset();
        if (stop.stop_requested())
            return {};
        throw;
    }
}
} // namespace rvc::models
