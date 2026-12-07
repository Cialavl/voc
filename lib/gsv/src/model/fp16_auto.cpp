#include "model/fp16_auto.hpp"

#include <charconv>
#include <format>
#include <regex>
#include <stdexcept>
#include <tuple>
#include <vector>
#ifdef GSV_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace gsv::model {
namespace {
std::vector<CudaDeviceInfo> inventory() {
    std::vector<CudaDeviceInfo> result;
#ifdef GSV_WITH_CUDA
    int count=0;
    if (cudaGetDeviceCount(&count)==cudaSuccess) {
        for (int i=0;i<count;++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p,i)==cudaSuccess)
                result.push_back({i,p.major,p.minor,p.totalGlobalMem,p.name});
        }
    }
#endif
    return result;
}
}

Fp16AutoDecision select_inference_device(std::span<const CudaDeviceInfo> devices) {
    Fp16AutoDecision best;
    best.reason="没有符合上游算力和显存条件的 CUDA 设备，选择 CPU FP32";
    static const std::regex series16("16[0-9]{2}");
    bool any_half=false;
    for (const auto& gpu : devices) {
        const int sm=gpu.major*10+gpu.minor;
        const double gib=static_cast<double>(gpu.memory_bytes)/(1024.*1024.*1024.);
        if (gib+0.4<4. || sm<61) continue;
        const bool half=sm>61 && !(sm==75 && std::regex_search(gpu.name,series16));
        any_half|=half;
        if (best.cuda_available && std::tie(gpu.major,gpu.minor,gib)<=
            std::tie(best.sm_major,best.sm_minor,best.total_memory_gb)) continue;
        best.cuda_available=true;
        best.index=gpu.index;
        best.sm_major=gpu.major;
        best.sm_minor=gpu.minor;
        best.total_memory_gb=gib;
        best.reason=std::format("cuda:{} {} (SM {}.{}, {:.2f} GiB)",gpu.index,gpu.name,gpu.major,gpu.minor,gib);
    }
    best.fp16=any_half;
    return best;
}

Fp16AutoDecision resolve_fp16_auto(bool use_cuda,int device_index) {
    if (!use_cuda) return select_inference_device({});
    const auto devices=inventory();
    if (device_index<0) return select_inference_device(devices);
    for (const auto& gpu : devices) {
        if (gpu.index==device_index) return select_inference_device(std::span(&gpu,1));
    }
    return select_inference_device({});
}

InferenceDevice parse_inference_device(std::string_view text) {
    if (text=="cpu") return {};
    if (text=="auto") {
        const auto selected=resolve_fp16_auto(true,-1);
        return {selected.cuda_available,selected.index,selected.fp16};
    }
    if (text=="cuda") return {true,0,{}};
    if (text.starts_with("cuda:")) {
        int index=-1;
        const auto [end,error]=std::from_chars(text.data()+5,text.data()+text.size(),index);
        if (error==std::errc{} && end==text.data()+text.size() && index>=0 && index<=127)
            return {true,index,{}};
    }
    throw std::invalid_argument("设备须为 auto、cpu、cuda 或 cuda:N");
}
}
