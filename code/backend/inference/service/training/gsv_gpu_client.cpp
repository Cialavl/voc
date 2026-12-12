module voc.training.gsv.gpu_client;
import std;
import voc.training.synthesis.gsv.gpu_abi;
import gsv;
import voc.inference.service.runtime;
import voc.foundation.paths;

namespace voc::training {
namespace {
using Run = int (*)(const GsvTrainRequest*, GsvTrainLogFn, GsvTrainProgressFn, GsvTrainCancelledFn, void*, char*, int);
using Available = int (*)();

struct Binding {
    gpu::RuntimeLibrary library;
    Run run = nullptr;
    Available available = nullptr;
};

const Binding& binding(const std::string& hint_dir = {}) {
    static const Binding selected = [&] {
        auto library = gpu::RuntimeLibrary::open_engine(VOC_INFERENCE_GSV, to_path(hint_dir));
        const auto version = library.symbol<decltype(&gsv_train_api_version)>("gsv_train_api_version");
        const auto run = library.symbol<Run>("gsv_train_run");
        const auto available = library.symbol<Available>("gsv_train_available");
        if (version && version() == 1 && run && available)
            return Binding{std::move(library), run, available};
        return Binding{};
    }();
    return selected;
}
}

bool gpu_training_available(const std::string& hint_dir) {
    const auto& client = binding(hint_dir);
    return client.available && client.available() != 0;
}

int run_gpu_training(const GsvTrainRequest& request, GsvTrainLogFn log, GsvTrainProgressFn progress,
                     GsvTrainCancelledFn cancelled, void* user, char* error, int error_size) {
    const auto& client = binding();
    if (!client.run) return -100;
    return client.run(&request, log, progress, cancelled, user, error, error_size);
}
}
