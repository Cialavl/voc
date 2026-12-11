module;
#include <ATen/Tensor.h>

export module tvlib.longcat.dit.aoti;
import std;

export extern "C++" {
// 内编 AOTI 静态模型运行器：导出包生成的 wrapper/kernel 已编进 exe，这里直接用 C ABI 跑推理。
// 不加载 .pyd，也不依赖 torch_cpu.dll；权重仍从模型包的 *_weights.blob 读取。

namespace tvlib::detail {

class AotiStaticRunner {
public:
    // 打开并 mmap 权重 blob，创建 AOTI 容器并加载常量（约 13.5GB，会拷进模型内部）。
    explicit AotiStaticRunner(const std::string& blob_path);
    ~AotiStaticRunner();
    AotiStaticRunner(const AotiStaticRunner&) = delete;
    AotiStaticRunner& operator=(const AotiStaticRunner&) = delete;

    std::vector<at::Tensor> run(const std::vector<at::Tensor>& args);

    std::size_t num_inputs() const { return num_inputs_; }
    std::size_t num_outputs() const { return num_outputs_; }

    // 实际使用的 DiT 内核 ISA（"AVX512" / "AVX2"）：CPUID 检测，可用 VOC_CPU_ISA=avx512|avx2 强制。
    const std::string& isa_name() const { return isa_; }

private:
    void release();

    void* container_ = nullptr;   // AOTInductorModelContainerHandle
    void* blob_map_ = nullptr;    // MapViewOfFile 视图（权重加载完即释放）
    void* file_handle_ = nullptr; // HANDLE
    void* map_handle_ = nullptr;  // HANDLE
    std::size_t num_inputs_ = 0;
    std::size_t num_outputs_ = 0;
    std::string blob_path_;
    std::string isa_;
};

} // namespace tvlib::detail
}
