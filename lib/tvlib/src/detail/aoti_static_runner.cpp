// 内编 AOTI 静态模型运行器：直接用 C ABI 跑 DiT（不加载 .pyd、不依赖 torch_cpu.dll）
#include "detail/aoti_static_runner.h"

#include "detail/aoti_static/dit_lt256_dispatch.h"
#include "support/text.h"

#include <torch/csrc/inductor/aoti_runtime/interface.h>
#include <torch/csrc/inductor/aoti_torch/tensor_converter.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvlib::detail {
namespace {

std::string aoti_last_error() {
    const char* message = nullptr;
    if (AOTInductorGetLastError(&message) == AOTI_RUNTIME_SUCCESS && message != nullptr && *message != '\0')
        return message;
    return "未知 AOTI 运行时错误";
}

void check(AOTIRuntimeError error, const char* what) {
    if (error == AOTI_RUNTIME_SUCCESS) return;
    throw std::runtime_error(std::string(what) + "：" + aoti_last_error());
}

AOTInductorModelContainerHandle handle_of(void* p) {
    return reinterpret_cast<AOTInductorModelContainerHandle>(p);
}

} // namespace

AotiStaticRunner::AotiStaticRunner(const std::string& blob_path) : blob_path_(blob_path) {
    // 先确定内核 ISA：CPU 连 AVX2 都没有时在这里给出明确错误，而不是等第一次推理时崩在非法指令上。
    isa_ = aoti_active_isa_name();

    const std::wstring wide = utf8_to_wide(blob_path);
    if (wide.empty()) throw std::runtime_error("AOTI 权重 blob 路径无效：" + blob_path);

    HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        throw std::runtime_error(std::format("打不开 AOTI 权重 blob：{}（错误码 {}）", blob_path, GetLastError()));
    file_handle_ = file;

    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size)) {
        release();
        throw std::runtime_error(std::format("读取 AOTI 权重 blob 大小失败：{}（错误码 {}）", blob_path, GetLastError()));
    }
    const auto file_size = static_cast<std::uint64_t>(size.QuadPart);

    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) {
        release();
        throw std::runtime_error(std::format("映射 AOTI 权重 blob 失败：{}（错误码 {}）", blob_path, GetLastError()));
    }
    map_handle_ = mapping;

    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        release();
        throw std::runtime_error(std::format("映射 AOTI 权重 blob 视图失败：{}（错误码 {}）", blob_path, GetLastError()));
    }
    blob_map_ = view;

    try {
        AOTInductorModelContainerHandle container = nullptr;
        check(AOTInductorModelContainerCreateWithDevice(&container, 1, "cpu", nullptr), "创建 AOTI 模型容器失败");
        container_ = container;

        std::uint64_t expected = 0;
        check(AOTInductorModelContainerGetConstantsBlobSize(container, &expected), "读取 AOTI 权重位图大小失败");
        if (expected != file_size)
            throw std::runtime_error(std::format(
                "AOTI 权重 blob 大小不匹配：内编模型要求 {} 字节，实际文件 {} 字节"
                "（模型包重新导出过，需要按 aoti_static/README.md 重新编译 tvlib）",
                expected, file_size));

        std::size_t inputs = 0, outputs = 0;
        check(AOTInductorModelContainerGetNumInputs(container, &inputs), "读取 AOTI 输入数量失败");
        check(AOTInductorModelContainerGetNumOutputs(container, &outputs), "读取 AOTI 输出数量失败");
        num_inputs_ = inputs;
        num_outputs_ = outputs;

        check(AOTInductorModelUpdateConstantsFromBlob(container, static_cast<const std::uint8_t*>(blob_map_)),
              "加载 AOTI 权重失败");
    } catch (...) {
        release();
        throw;
    }

    // 常量已经拷进模型内部缓冲区，映射可以释放（省掉 13GB 文件映射）
    UnmapViewOfFile(blob_map_);
    blob_map_ = nullptr;
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
}

AotiStaticRunner::~AotiStaticRunner() { release(); }

void AotiStaticRunner::release() {
    if (container_ != nullptr) {
        (void)AOTInductorModelContainerDelete(handle_of(container_));
        container_ = nullptr;
    }
    if (blob_map_ != nullptr) {
        UnmapViewOfFile(blob_map_);
        blob_map_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
}

std::vector<at::Tensor> AotiStaticRunner::run(const std::vector<at::Tensor>& args) {
    if (container_ == nullptr || num_outputs_ == 0) return {};

    auto input_handles = torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(args);
    std::vector<AtenTensorHandle> output_handles(num_outputs_, nullptr);
    const auto error = AOTInductorModelContainerRun(handle_of(container_), input_handles.data(), input_handles.size(),
                                                    output_handles.data(), output_handles.size(), nullptr, nullptr);
    if (error != AOTI_RUNTIME_SUCCESS) {
        torch::aot_inductor::free_unstolen_handles(input_handles);
        throw std::runtime_error("AOTI 推理失败：" + aoti_last_error());
    }
    return torch::aot_inductor::alloc_tensors_by_stealing_from_handles(output_handles.data(), output_handles.size());
}

} // namespace tvlib::detail
