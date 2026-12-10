#include "lib/inference/service/gsv/detail/gsv_gpu_client.h"

#include <windows.h>

#include <filesystem>
#include <vector>

#include "lib/foundation/paths/fsutil.h"
#include "lib/foundation/text/text.h"

namespace voc::gpu {
namespace {

using CreateFn = void* (*)();
using DestroyFn = void (*)(void*);
using AvailableFn = int (*)();
using RunFn = int (*)(void*, const GsvGpuRequest*, GsvGpuLogFn, GsvGpuProgressFn, GsvGpuCancelledFn, void*);
using RunV2Fn = int (*)(void*, const GsvGpuRequest*, const GsvGpuOptions*,
                        GsvGpuLogFn, GsvGpuProgressFn, GsvGpuCancelledFn, void*);
using RunV3Fn = int (*)(void*, const GsvGpuRequest*, const GsvGpuOptions*, const GsvGpuWeights*,
                        GsvGpuLogFn, GsvGpuProgressFn, GsvGpuCancelledFn, void*);
using RunV4Fn = decltype(&gsv_gpu_run_v4);

} // namespace

bool GsvGpuClient::load(const std::string& hint_dir, std::string* error) {
	if (loaded()) return true;
    const std::filesystem::path hint = hint_dir.empty() ? std::filesystem::path{} : to_path(hint_dir) / L"gsv_gpu.dll";
    const auto engine = installed_module(engine_filename(VOC_INFERENCE_GSV));
    for (const auto& candidate : {override_file(L"GSV_GPU_DLL"), engine, installed_module(L"gsv_gpu.dll"), hint,
                                  std::filesystem::path(L"gsv_gpu.dll")}) {
        auto module = candidate == engine ? RuntimeLibrary::open_engine(VOC_INFERENCE_GSV)
                                         : RuntimeLibrary::open(candidate);
        if (!module) continue;
		const auto create_fn = module.symbol<CreateFn>("gsv_gpu_create");
		const auto destroy_fn = module.symbol<DestroyFn>("gsv_gpu_destroy");
		const auto available_fn = module.symbol<AvailableFn>("gsv_gpu_available");
		const auto run_fn = module.symbol<RunFn>("gsv_gpu_run");
		if (!create_fn || !destroy_fn || !available_fn || !run_fn || !module.pin_for_process()) {
			continue;
		}
		load_weights_ = module.symbol<decltype(load_weights_)>("gsv_gpu_load_weights");
		create_ = reinterpret_cast<void*>(create_fn);
		destroy_ = reinterpret_cast<void*>(destroy_fn);
		available_ = reinterpret_cast<void*>(available_fn);
		run_ = reinterpret_cast<void*>(run_fn);
		run_v2_ = module.symbol<void*>("gsv_gpu_run_v2");
		run_v3_ = module.symbol<void*>("gsv_gpu_run_v3");
		run_v5_ = module.symbol<void*>("gsv_gpu_run_v5");
		run_v4_ = module.symbol<void*>("gsv_gpu_run_v4");
		train_run_ = module.symbol<GsvTrainRunFn>("gsv_train_run");
		train_available_ = module.symbol<GsvTrainAvailableFn>("gsv_train_available");
		module_ = std::move(module);
		return true;
	}
	if (error != nullptr) {
		*error = "无法加载 GPT-SoVITS GPU 后端（voc_torch_gpu.dll 或 GSV_GPU_DLL）";
	}
	return false;
}

bool GsvGpuClient::loaded() const { return static_cast<bool>(module_); }

bool GsvGpuClient::available() const {
	if (available_ == nullptr) return false;
	return reinterpret_cast<AvailableFn>(available_)() != 0;
}

void* GsvGpuClient::create() {
	if (create_ == nullptr) return nullptr;
	return reinterpret_cast<CreateFn>(create_)();
}

void GsvGpuClient::destroy(void* handle) {
	if (destroy_ != nullptr && handle != nullptr) reinterpret_cast<DestroyFn>(destroy_)(handle);
}

int GsvGpuClient::run(void* handle, const GsvGpuRequest& request, const GsvGpuOptions& options,
	const GsvGpuWeights* weights, const GsvGpuAdvancedOptions* advanced, bool semantic_streaming,
	GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
	GsvGpuCancelledFn cancelled_fn, void* user) {
	if (semantic_streaming) {
		if (!run_v5_) return -100;
		return reinterpret_cast<decltype(&gsv_gpu_run_v5)>(run_v5_)(handle,&request,&options,weights,advanced,1,log_fn,progress_fn,cancelled_fn,user);
	}
	if (run_v4_) {
		return reinterpret_cast<RunV4Fn>(run_v4_)(handle, &request, &options, weights, advanced,
			log_fn, progress_fn, cancelled_fn, user);
	}
	if (advanced) return -100;
	if (run_v3_ != nullptr) {
		return reinterpret_cast<RunV3Fn>(run_v3_)(handle, &request, &options, weights, log_fn, progress_fn, cancelled_fn, user);
	}
	if (weights != nullptr) return -100;
	if (run_v2_ != nullptr) {
		return reinterpret_cast<RunV2Fn>(run_v2_)(handle, &request, &options, log_fn, progress_fn, cancelled_fn, user);
	}
	if (run_ == nullptr) return -100;
	return reinterpret_cast<RunFn>(run_)(handle, &request, log_fn, progress_fn, cancelled_fn, user);
}

GsvGpuClient& gsv_gpu_client() {
	static GsvGpuClient client;
	return client;
}

int GsvGpuClient::train_available() const {
	return train_available_ ? train_available_() : 0;
}

int GsvGpuClient::train(const GsvTrainRequest& request, GsvTrainLogFn log_fn,
	GsvTrainProgressFn progress_fn, GsvTrainCancelledFn cancelled_fn, void* user,
	char* error, int error_size) const {
	if (train_run_ == nullptr) return -100;
	return train_run_(&request, log_fn, progress_fn, cancelled_fn, user, error, error_size);
}

int GsvGpuClient::load_weights(void* handle, const char* models, GsvGpuPrecision precision,
                               const GsvGpuWeights* weights, GsvGpuLogFn log, void* user) const {
	return load_weights_ ? load_weights_(handle, models, precision, weights, log, user) : -2;
}

} // namespace voc::gpu
