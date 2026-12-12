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
