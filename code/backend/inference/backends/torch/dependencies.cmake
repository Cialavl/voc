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
