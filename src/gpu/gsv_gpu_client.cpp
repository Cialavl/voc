#include "gpu/gsv_gpu_client.h"

#include <windows.h>

#include <filesystem>
#include <vector>

#include "core/fsutil.h"
#include "core/text.h"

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

std::wstring to_wide(const std::string& text) { return utf8_to_wide(text); }

std::string env_utf8(const char* name) {
	wchar_t buffer[32768];
	const DWORD length = GetEnvironmentVariableW(utf8_to_wide(name).c_str(), buffer, static_cast<DWORD>(std::size(buffer)));
	if (length == 0 || length >= std::size(buffer)) return {};
	return wide_to_utf8(std::wstring_view(buffer, length));
}

} // namespace

bool GsvGpuClient::load(const std::string& hint_dir, std::string* error) {
	if (loaded()) return true;
	std::vector<std::wstring> candidates;
	if (const std::string env = env_utf8("GSV_GPU_DLL"); !env.empty()) candidates.push_back(to_wide(env));
	if (!hint_dir.empty()) candidates.push_back(to_wide(path_join(hint_dir, "gsv_gpu.dll")));
	{
		wchar_t exe_path[MAX_PATH] = {0};
		if (GetModuleFileNameW(nullptr, exe_path, MAX_PATH) > 0) {
			std::wstring path(exe_path);
			const std::size_t slash = path.find_last_of(L"\\/");
			if (slash != std::wstring::npos) candidates.push_back(path.substr(0, slash + 1) + L"gsv_gpu.dll");
		}
	}
	candidates.push_back(L"gsv_gpu.dll");

	for (const std::wstring& candidate : candidates) {
		HMODULE module = LoadLibraryW(candidate.c_str());
		if (module == nullptr) continue;
		const auto create_fn = reinterpret_cast<CreateFn>(GetProcAddress(module, "gsv_gpu_create"));
		const auto destroy_fn = reinterpret_cast<DestroyFn>(GetProcAddress(module, "gsv_gpu_destroy"));
		const auto available_fn = reinterpret_cast<AvailableFn>(GetProcAddress(module, "gsv_gpu_available"));
		const auto run_fn = reinterpret_cast<RunFn>(GetProcAddress(module, "gsv_gpu_run"));
		if (!create_fn || !destroy_fn || !available_fn || !run_fn) {
			FreeLibrary(module);
			continue;
		}
		module_ = module;
		load_weights_ = reinterpret_cast<decltype(load_weights_)>(GetProcAddress(module, "gsv_gpu_load_weights"));
		create_ = reinterpret_cast<void*>(create_fn);
		destroy_ = reinterpret_cast<void*>(destroy_fn);
		available_ = reinterpret_cast<void*>(available_fn);
		run_ = reinterpret_cast<void*>(run_fn);
		run_v2_ = reinterpret_cast<void*>(GetProcAddress(module, "gsv_gpu_run_v2"));
		run_v3_ = reinterpret_cast<void*>(GetProcAddress(module, "gsv_gpu_run_v3"));
		run_v5_ = reinterpret_cast<void*>(GetProcAddress(module, "gsv_gpu_run_v5"));
		run_v4_ = reinterpret_cast<void*>(GetProcAddress(module, "gsv_gpu_run_v4"));
		train_run_ = reinterpret_cast<GsvTrainRunFn>(GetProcAddress(module, "gsv_train_run"));
		train_available_ = reinterpret_cast<GsvTrainAvailableFn>(GetProcAddress(module, "gsv_train_available"));
		return true;
	}
	if (error != nullptr) {
		*error = "无法加载 gsv_gpu.dll（可设置 GSV_GPU_DLL，或把 DLL 放到 exe 同目录 / gsv_cpp/out/bin）";
	}
	return false;
}

bool GsvGpuClient::loaded() const { return module_ != nullptr; }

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
