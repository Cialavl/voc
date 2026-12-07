# FlashAttention 2.8.3 CUDA kernel images

The V5 decoder uses the upstream FP16 split-KV kernel for 32 features per head. The C++ launcher in `tools/hubert_cuda/flash_kernel.cpp` loads the ELF image for the active GPU through the CUDA Driver API. It checks the driver-reported parameter size against `Flash_fwd_params` before launching the kernel.

The images come from the Windows CUDA 12.8 / Torch 2.7 distribution pinned by the source project. To reproduce the extraction, unpack the wheel as a ZIP, verify the SHA-256 of `flash_attn_2_cuda.cp312-win_amd64.pyd` is `7f2ab139466380729c602985ff7aff634fe33aa520dba48aa5d2bb86b12246d4`, and run `cuobjdump --extract-elf all flash_attn_2_cuda.cp312-win_amd64.pyd` in an empty directory. Copy the four ELF files below under their installed names. [Pinned distribution](https://modelscope.cn/models/FlowerCry/gpt-sovits-7z-pacakges/resolve/master/wheels/cu128/flash_attn-2.8.3%2Bcu12torch2.7cxx11abiFALSE-cp312-cp312-win_amd64.whl)

| Extracted filename suffix | Installed name | SHA-256 |
|---|---|---|
| `.253.sm_80.cubin` | `cache32_sm_80.cubin` | `aaa36425bfd4bf2279630c9fd4fb0be9330577ce76dfbf6a303e98e224c85ac2` |
| `.254.sm_90.cubin` | `cache32_sm_90.cubin` | `7f8c56e0eeade14c8b26a2e2c8e2c74570d256127982420efd945bc05b304156` |
| `.255.sm_100.cubin` | `cache32_sm_100.cubin` | `be91925486f305593e28a5ee74c63729bf7c62a72038d2fbade2bef99c32e5af` |
| `.256.sm_120.cubin` | `cache32_sm_120.cubin` | `f09a7df1fb494798752bb0b88e40f52cdb8d3ac0f0f59181402331499c1fa028` |

`flash.h` preserves the device argument layout, including `PhiloxCudaState`. The build installs the four GPU images and the FlashAttention and CUTLASS notices under `hubert-cu128/flash-attention`.
