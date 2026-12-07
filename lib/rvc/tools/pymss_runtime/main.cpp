#include "models/detail/pymss_wire.hpp"
#include <torch/version.h>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <bit>
#ifdef RVC_PYMSS_WORKER
#include "rvc/models/separation_model.hpp"
#endif
#include <fstream>
static_assert(TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 7 && TORCH_VERSION_PATCH == 1);

namespace {
using namespace rvc::models;
using namespace pymss_wire;
void send(Tag tag, int64_t size, const void *data = nullptr) {
    const Message header{tag, size};
    if (std::fwrite(&header, sizeof(header), 1, stdout) != 1 ||
        (data && std::fwrite(data, 1, size, stdout) != static_cast<size_t>(size)) || std::fflush(stdout))
        throw std::runtime_error("PyMSS output pipe closed");
}
void receive(void *data, size_t n) {
    if (std::fread(data, 1, n, stdin) != n)
        throw std::runtime_error("Incomplete PyMSS input");
}
int serve(auto &model) {
    Message request;
    std::vector<char> bytes;
    c10::List<std::string> stems;
    for (const auto &stem : model.instruments())
        stems.push_back(stem);
    bytes = torch::pickle_save(c10::ivalue::Tuple::create({model.sample_rate(), stems}));
    send(Tag::model, bytes.size(), bytes.data());
    while (std::fread(&request, sizeof(request), 1, stdin) == 1) {
        if (request.tag != Tag::waveform || request.size <= 0)
            throw std::runtime_error("Invalid waveform");
        int64_t channels = 0;
        receive(&channels, sizeof(channels));
        if (channels < 1 || channels > 2)
            throw std::runtime_error("Invalid channel count");
        auto input = torch::empty({channels, request.size}, at::kFloat);
        receive(input.data_ptr(), input.nbytes());
        const auto output = model.separate(
            input, {}, [](float x) { send(Tag::progress, std::bit_cast<int64_t>(static_cast<double>(x))); });
        for (const auto &track : output) {
            const auto pcm = track.audio.to(at::kCPU, at::kFloat).contiguous();
            if (pcm.dim() != 2 || pcm.size(1) != request.size)
                throw std::runtime_error("Invalid separation output shape");
            send(Tag::stem, pcm.size(0));
            const auto len = static_cast<int64_t>(track.name.size());
            if (std::fwrite(&len, sizeof(len), 1, stdout) != 1 ||
                std::fwrite(track.name.data(), 1, len, stdout) != len ||
                std::fwrite(pcm.data_ptr(), 1, pcm.nbytes(), stdout) != pcm.nbytes())
                throw std::runtime_error("Unable to write stem");
        }
        send(Tag::finished, output.size());
    }
    return 0;
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    try {
        if (argc != 4)
            throw std::invalid_argument("Expected weights, config and torch device");
        Message request;
        receive(&request, sizeof(request));
        if (request.tag != Tag::settings || request.size <= 0 || request.size > 1048576)
            throw std::runtime_error("Invalid PyMSS options");
        std::vector<char> bytes(static_cast<size_t>(request.size));
        receive(bytes.data(), bytes.size());
        c10::InferenceMode guard;
        const auto payload = torch::pickle_load(bytes);
        const auto opts = options(payload);
        const torch::Device device(std::filesystem::path(argv[3]).string());
        if (device.is_cuda()) {
            // MSSeparator benchmarks cuDNN algorithms on construction. Reference
            // comparisons can pin both runtimes to cuDNN's heuristic selection.
            const char* benchmark = std::getenv("RVC_PYMSS_CUDNN_BENCHMARK");
            at::globalContext().setBenchmarkCuDNN(!benchmark || std::string_view(benchmark) != "0");
        }
        if (payload.toGenericDict().contains("legacy") && payload.toGenericDict().at("legacy").toBool()) {
#ifdef RVC_PYMSS_WORKER
            SeparationModel model(argv[1], argv[2], device, opts);
            return serve(model);
#else
            throw std::invalid_argument("Legacy Demucs support requires the native yaml-cpp SDK");
#endif
        }
        Roformer model(argv[1], argv[2], device, opts);
        return serve(model);
    } catch (const std::exception &error) {
        const auto msg = std::string(error.what()).substr(0, 65536);
        try {
            send(Tag::error, msg.size(), msg.data());
        } catch (...) {
        }
        return 1;
    }
}
