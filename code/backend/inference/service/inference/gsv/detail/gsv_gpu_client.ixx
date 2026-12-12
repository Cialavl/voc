export module voc.inference.service.gsv.detail.gsv_gpu_client;
import std;
export import gsv;
export import voc.inference.service.runtime;

export extern "C++" {

// GSV 推理服务客户端：把 libtorch CUDA / cublas / cudnn 依赖留在 DLL 内，
// 主 exe（CUDA-free）只在用户选择 CUDA 时才加载它；加载失败/无 GPU 时回退 CPU 引擎。

namespace voc::gpu {

struct GsvGpuClient {
	// hint_dir：主程序目录缺少插件时尝试此目录。
	bool load(const std::string& hint_dir, std::string* error);
	bool loaded() const;
	bool available() const;   // DLL 内 torch::cuda::is_available()
	bool supports_extended_options() const { return run_v2_ || run_v3_ || run_v4_; }
	bool supports_weight_sources() const { return run_v3_ || run_v4_; }
	bool supports_semantic_streaming() const { return run_v5_ != nullptr; }
	bool supports_advanced_options() const { return run_v4_ != nullptr; }
	bool supports_preload() const { return load_weights_ != nullptr; }
	int load_weights(void* handle, const char* models, GsvGpuPrecision precision,
	                 const GsvGpuWeights* weights, GsvGpuLogFn log, void* user) const;

    // Older modules resolve the frontend beside the model directory.
    bool set_frontend(void* handle, const std::string& directory) const {
        return !set_frontend_ || set_frontend_(handle, directory.c_str()) == 0;
    }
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
    int (*set_frontend_)(void*, const char*) = nullptr;
	decltype(&gsv_gpu_load_weights) load_weights_ = nullptr;
};

} // namespace voc::gpu

}
