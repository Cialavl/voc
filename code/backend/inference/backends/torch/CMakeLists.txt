# Torch 后端：LibTorch 静态依赖、脚本/运行时封装、链接桩与 CUDA 对象库
# （原 dependencies.cmake、script.cmake、gpu.cmake 合并到此）。

# ---- LibTorch 静态链接（全量归档后由 link_stubs.cpp 补齐 CUPTI / fmt / mimalloc 符号）----
add_library(voc_torch_headers INTERFACE)
target_include_directories(voc_torch_headers SYSTEM INTERFACE
    "${LIBTORCH_ROOT}/include"
    "${LIBTORCH_ROOT}/include/torch/csrc/api/include")

add_library(voc_torch INTERFACE)
target_link_libraries(voc_torch INTERFACE voc_torch_headers)
target_link_directories(voc_torch INTERFACE
    "${LIBTORCH_ROOT}/lib"
    "${LIBTORCH_ROOT}/lib/mimalloc-2.5"
    "${CPP_LIBS_ROOT}/Boost/lib"
    "${OPENBLAS_ROOT}/lib"
    "${CPP_LIBS_ROOT}/sentencepiece/lib"
    "${ONEMPI_LIB_DIR}")
target_link_libraries(voc_torch INTERFACE
    torch.lib torch_cpu.lib c10.lib
    dnnl.lib kineto.lib libittnotify.lib libprotobuf.lib libprotobuf-lite.lib
    sleef.lib cpuinfo.lib openblas.lib onnx.lib onnx_proto.lib
    libiomp5md.lib advapi32.lib sentencepiece.lib
    libboost_locale-vc145-mt-s-x64-1_91.lib
    delayimp.lib)
target_link_options(voc_torch INTERFACE /IGNORE:4217)

# ---- Torch 脚本运行时封装（原 script.cmake）----
function(voc_add_torch_script sdk_target)
    if (TARGET voc_torch_script)
        message(FATAL_ERROR "voc_torch_script 已存在：只能由 Torch 后端组合根创建一次")
    endif ()
    if (NOT TARGET ${sdk_target})
        message(FATAL_ERROR "voc_add_torch_script: SDK 目标 ${sdk_target} 尚未定义")
    endif ()
    set(source_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    add_library(voc_torch_script STATIC "${source_dir}/script.cpp" "${source_dir}/runtime.cpp")
    voc_configure_msvc(voc_torch_script)
    # script.h is a backend-private header (torch::jit types must not leak through
    # a module interface); only the pure runtime entry remains a module interface.
    target_sources(voc_torch_script PUBLIC FILE_SET CXX_MODULES BASE_DIRS "${source_dir}" FILES
        "${source_dir}/runtime.ixx")
    # PUBLIC: 消费 voc_torch_script 的目标同时获得 LibTorch 头路径与静态库链接闭包。
    target_link_libraries(voc_torch_script PUBLIC $<BUILD_INTERFACE:${sdk_target}>)
endfunction()

# 组合根：主工程构建中 voc_torch_script 只由 Torch 后端在此创建并配置。
voc_add_torch_script(voc_torch)

# CPU 可执行/静态库链入 LibTorch 所需的最终链接支撑。
# 与 GPU 插件 voc_torch_cuda 分开：CPU 构建用 VOC_STUB_CUDART 补齐 cudart 符号，
# GPU 插件继续由 voc_torch_cuda 自己编入链接桩并使用真实 cudart；
# 两套桩定义互斥，同一最终目标只能收到其中之一。
add_library(voc_torch_cpu_stubs OBJECT "${CMAKE_CURRENT_LIST_DIR}/link_stubs.cpp")
voc_configure_msvc(voc_torch_cpu_stubs)
target_compile_definitions(voc_torch_cpu_stubs PRIVATE VOC_STUB_CUDART=1)
target_link_libraries(voc_torch_cpu_stubs PRIVATE voc_torch_script voc_torch)

add_library(voc_torch_cpu_link INTERFACE)
# 用 $<TARGET_OBJECTS:...> 把链接桩对象直接传给最终可执行文件；
# 仅把 OBJECT 目标放进 INTERFACE 链时，CMake 不会经中间静态库把它带到最终链接。
target_link_libraries(voc_torch_cpu_link INTERFACE "$<TARGET_OBJECTS:voc_torch_cpu_stubs>")
target_link_options(voc_torch_cpu_link INTERFACE
    /STACK:16777216
    /WHOLEARCHIVE:torch.lib
    /WHOLEARCHIVE:torch_cpu.lib
    /WHOLEARCHIVE:c10.lib)

# ---- CUDA 对象库（原 gpu.cmake）----
if (voc_torch_gpu IN_LIST voc_gpu_targets)
    add_library(voc_torch_cuda OBJECT link_stubs.cpp)
    voc_configure_msvc(voc_torch_cuda)
    target_link_libraries(voc_torch_cuda PUBLIC voc_torch_script voc_torch
        torch_cuda.lib c10_cuda.lib
        CUDA::cudart_static CUDA::cublas CUDA::cublasLt CUDA::curand CUDA::cufft
        CUDA::cusparse CUDA::cusolver CUDA::nvrtc CUDA::cuda_driver
        "${CUDAToolkit_LIBRARY_DIR}/cudnn.lib")

    target_link_options(voc_torch_cuda INTERFACE
        /STACK:16777216
        /WHOLEARCHIVE:torch.lib /WHOLEARCHIVE:torch_cpu.lib /WHOLEARCHIVE:c10.lib
        /WHOLEARCHIVE:torch_cuda.lib /WHOLEARCHIVE:c10_cuda.lib
        /DELAYLOAD:cublas64_13.dll /DELAYLOAD:cublasLt64_13.dll
        /DELAYLOAD:cudnn64_9.dll /DELAYLOAD:cufft64_12.dll
        /DELAYLOAD:cusparse64_12.dll /DELAYLOAD:cusolver64_12.dll
        /DELAYLOAD:nvrtc64_130_0.dll /IGNORE:4199)
endif ()

add_subdirectory(training)
