#pragma once
// gsv_gpu.dll 动态加载封装：把 libtorch CUDA / cublas / cudnn 依赖留在 DLL 内，
// 主 exe（CUDA-free）只在用户选择 CUDA 时才加载它；加载失败/无 GPU 时回退 CPU 引擎。
#include "lib/inference/service/detail/runtime_library.h"
#include "gsv/gpu_abi.h"
#include "gsv/train_abi.h"

#include <string>

namespace voc::gpu {

using GsvTrainRunFn = int (*)(const GsvTrainRequest*, GsvTrainLogFn, GsvTrainProgressFn,
                              GsvTrainCancelledFn, void*, char*, int);
using GsvTrainAvailableFn = int (*)();

struct GsvGpuClient {
	// hint_dir：优先在该目录找 gsv_gpu.dll（通常传 cfg.gsv_root/out/bin）。
	bool load(const std::string& hint_dir, std::string* error);
	bool loaded() const;
	bool available() const;   // DLL 内 torch::cuda::is_available()
	bool supports_extended_options() const { return run_v2_ || run_v3_ || run_v4_; }
	bool supports_weight_sources() const { return run_v3_ || run_v4_; }
	bool supports_semantic_streaming() const { return run_v5_ != nullptr; }
	bool supports_advanced_options() const { return run_v4_ != nullptr; }
	bool supports_preload() const { return load_weights_ != nullptr; }
	bool supports_training() const { return train_run_ != nullptr && train_available_ != nullptr; }
	int train_available() const;
	int train(const GsvTrainRequest& request, GsvTrainLogFn log_fn, GsvTrainProgressFn progress_fn,
	          GsvTrainCancelledFn cancelled_fn, void* user, char* error, int error_size) const;
	int load_weights(void* handle, const char* models, GsvGpuPrecision precision,
	                 const GsvGpuWeights* weights, GsvGpuLogFn log, void* user) const;

	void* create();
	void destroy(void* handle);
	int run(void* handle, const GsvGpuRequest& request, const GsvGpuOptions& options, const GsvGpuWeights* weights,
		const GsvGpuAdvancedOptions* advanced, bool semantic_streaming,
		GsvGpuLogFn log_fn, GsvGpuProgressFn progress_fn,
		GsvGpuCancelledFn cancelled_fn, void* user);

private:
	RuntimeLibrary module_;
	void* create_ = nullptr;
	void* destroy_ = nullptr;
	void* run_ = nullptr;
	void* run_v2_ = nullptr;
	void* run_v3_ = nullptr;
	void* run_v4_ = nullptr;
	void* run_v5_ = nullptr;
	void* available_ = nullptr;
	decltype(&gsv_gpu_load_weights) load_weights_ = nullptr;
	GsvTrainRunFn train_run_ = nullptr;
	GsvTrainAvailableFn train_available_ = nullptr;
};

GsvGpuClient& gsv_gpu_client();

} // namespace voc::gpu
