# LongCat 3.5B 合成库

`tvlib` 将台词和音色包合成为 24 kHz、16 位、单声道 WAV。公开接口在 [tvlib.ixx](tvlib.ixx)，调用方导入 `tvlib.runtime`。本库只提供同步计算能力（加载、生成、卸载）；工作台和命令行通过[合成业务](../../../../workflows/synthesis/longcat/)与[推理服务](../../../../inference/service/inference/longcat/)使用该模型，后台线程、事件队列和会话生命周期归推理服务所有。

## 从请求到音频

| 位置 | 职责 |
| --- | --- |
| [src/tts.cpp](src/tts.cpp)、[src/engine.cpp](src/engine.cpp) | 阻塞接口与模型生命周期 |
| [src/detail](src/detail/) | 文本规范化、分块、时长估计、音频拼接与写出 |
| [src/model](src/model/) | 组合模型、参考音色与采样过程 |
| [text_encoder](text_encoder/) | SentencePiece 分词、掩码和文本嵌入 |
| [dit](dit/) | AOTInductor 图、权重装载和 CPU 内核 |
| [vae](vae/) | 参考音编码与生成语音解码 |

`models_dir` 通常为 `models/longcat/longcat_3.5b/`，需要 `text_encoder.pt`、`vae_decoder.pt`、`vae_encoder.pt`、`umt5_spiece.model` 和 `dit_lt256_pkg/`。自定义编码器通过 `Request::encoder` 指定。DiT 包提供 `shape.txt` 和匹配的 `*_weights.blob`。

`voice_dir` 指向单个音色包，包含带 `prompt_wav`、`prompt_dur` 的 `profile.pt` 及 UTF-8 参考台词 `source.txt`。文本和路径按 UTF-8 传入，输出使用可写的 WAV 路径。

## 选择合成接口

### 阻塞调用

以下函数可在工作线程中调用。路径由调用方提供，`Result` 返回成功状态、取消状态、错误、输出路径和音频时长。

~~~cpp
import std;
import tvlib.runtime;

tvlib::Result render(std::string models, std::string voice,
                     std::string wav, std::stop_token stop) {
    tvlib::Request request;
    request.models_dir = std::move(models);
    request.voice_dir = std::move(voice);
    request.text = "今天天气真好。";
    request.out_wav = std::move(wav);
    request.steps = 32;
    request.guidance = 4.0f;
    request.use_apg = true;

    tvlib::Events events;
    events.step = [](int step, int total, double seconds) {
        std::println("{}/{}  {:.2f} s", step, total, seconds);
    };
    return tvlib::synthesize(request, events, stop);
}
~~~

`tvlib::synthesize` 默认启用进程内缓存，相同模型目录、编码器和音色包可复用已加载状态。并发调用串行执行。`tvlib::release_cache()` 释放缓存，`tvlib::set_cache_enabled(false)` 关闭缓存。首次调用的加载时间需与连续生成时间分开计算。

### 显式管理模型

`Engine` 适合由单一调用方控制模型加载与卸载。`load` 返回 `Status`。`generate` 要求请求与已加载的模型、编码器和音色匹配。`synthesize` 可根据请求按需加载。不同线程访问同一个 `Engine` 时由调用方串行化。

~~~cpp
tvlib::Engine engine;
const auto status = engine.load(req.models_dir, req.voice_dir, events);
if (status.ok) {
    const auto result = engine.generate(req, events);
    // 检查 result.ok、result.cancelled 和 result.error。
}
engine.unload();
~~~

此片段假定 `req` 和 `events` 已初始化，使用默认编码器。可用 `matches(req)` 检查是否能复用状态。

### 后台任务与事件

`tvlib` 不再导出后台线程或事件队列。需要异步加载、取消、进度/日志事件和常驻会话时，使用推理服务模块 `voc.inference.longcat` 的 `LongCatSession`：它在内部持有一个 `tvlib::Engine`，并在服务层管理任务和事件。`Engine` 本身仍是非线程安全的同步接口，由调用方保证同一时刻只有一个线程访问。

## 构建与链接

工作台通过 `tvlib::tvlib` 链接。使用主工程时，在 `code/` 下执行 `cmake --preset backend` 和 `cmake --build --preset sdk`。后者构建 `tvlib_install`，将 `TvlibSDK` 组件安装到 `C:/Cpp_Libs/mt/lib/Release/tvlib/`。可用 `-DTVLIB_INSTALL_PREFIX=...` 设置 SDK 位置。主应用 `install` 只发布运行文件。独立配置本目录时，标准 `install` 仍安装 SDK，路径由该独立工程的 `CMAKE_INSTALL_PREFIX` 决定。

单独生成示例时，从仓库根目录运行以下命令，输出位置由 `TVLIB_OUTPUT_DIR` 指定。

~~~powershell
$src = 'code/backend/models/torch/longcat/longcat_3.5b'
$dest = Join-Path $PWD 'build/tvlib/artifacts'
cmake -S $src -B build/tvlib -G Ninja -DCMAKE_BUILD_TYPE=Release "-DTVLIB_OUTPUT_DIR=$dest" -DTVLIB_BUILD_TOOLS=ON
cmake --build build/tvlib --target tv_demo --parallel 4
.\build\tvlib\artifacts\bin\tv_demo.exe --selftest
~~~

[tv_demo](tools/tv_demo.cpp) 的 `--selftest` 检查文本与 WAV 处理，真实合成需要 `--models`、`--voice`、`--text` 和输出路径。运行时应能找到 Intel OpenMP 运行库 `libiomp5md.dll`。

[CMake 配置](CMakeLists.txt)使用 MSVC x64、CMake 4.5+、Ninja、`/MT` 和默认 `CPP_LIBS_ROOT=C:/Cpp_Libs/mt/lib/Release`。第三方依赖包含静态 LibTorch、SentencePiece、Boost.Locale、OpenBLAS 和 OpenMP。使用导入的 `tvlib::tvlib` 可继承库依赖、`/STACK:16777216` 以及 Torch、Torch CPU 和 c10 的 `/WHOLEARCHIVE` 链接选项。[Torch 链接实现](../../../../inference/backends/torch/link_stubs.cpp)提供配套桩符号。

默认 `TVLIB_WITH_CUDA=OFF`。开启链接选项不会生成 CUDA 版 DiT 权重或内核。随源码提供的 [DiT 静态实现](dit/aoti_static/README.md)采用 AVX2 或 AVX512，完整合成路径按 CPU 使用。`TVLIB_THREADS` 用于设置线程数，线程池初始化后更改需重新启动进程。
