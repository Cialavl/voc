# LongCat 3.5B 合成库

`tvlib` 将台词和音色包合成为 24 kHz、16 位、单声道 WAV。公开接口在 [tvlib.ixx](tvlib.ixx)，调用方导入 `tvlib.runtime`。工作台通过[合成业务](../../../../workflows/synthesis/longcat/)和[推理服务](../../../../inference/service/inference/longcat/)使用该模型。

## 从请求到音频

| 位置 | 职责 |
| --- | --- |
| [src/tts.cpp](src/tts.cpp)、[src/engine.cpp](src/engine.cpp)、[src/runner.cpp](src/runner.cpp) | 阻塞接口、模型生命周期、后台任务和事件 |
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

### 后台任务

`Runner` 持有独立的 `Engine`。先调用 `load(request)`，在主线程通过 `drain()` 消费事件。收到成功的 `Loaded` 后再对匹配的请求调用 `start(request)`。忙碌时两种提交都可能返回 `false`。

- `Log` 和 `Stage` 报告日志与阶段。`Plan`、`Chunk` 和 `Step` 提供总段数、当前段与采样进度。
- `Saved` 报告输出文件，`Finished` 标明成功或取消。`result()` 获取最终结果。
- `cancel()` 请求协作式取消。`release_async()` 异步释放，`reset()` 会等待在途任务结束后清理模型。

## 构建与链接

[工作台构建](../../../../../README.md)使用 `tvlib::tvlib`，Release 库输出为 `out/lib/tvlib.lib`。单独生成示例时，从项目根目录运行以下命令，输出位置由 `TVLIB_OUTPUT_DIR` 指定。

~~~powershell
$src = 'code/backend/models/torch/longcat/longcat_3.5b'
$dest = Join-Path $PWD 'build/tvlib/artifacts'
cmake -S $src -B build/tvlib -G Ninja -DCMAKE_BUILD_TYPE=Release "-DTVLIB_OUTPUT_DIR=$dest" -DTVLIB_BUILD_TOOLS=ON
cmake --build build/tvlib --target tv_demo --parallel 16
.\build\tvlib\artifacts\bin\tv_demo.exe --selftest
~~~

[tv_demo](tools/tv_demo.cpp) 的 `--selftest` 检查文本与 WAV 处理，真实合成需要 `--models`、`--voice`、`--text` 和输出路径。运行时应能找到 Intel OpenMP 运行库 `libiomp5md.dll`。

[CMake 配置](CMakeLists.txt)使用 MSVC x64、CMake 4.5+、Ninja、`/MT` 和默认 `CPP_LIBS_ROOT=C:/Cpp_Libs/mt/lib/Release`。第三方依赖包含静态 LibTorch、SentencePiece、Boost.Locale、OpenBLAS 和 OpenMP。使用导入的 `tvlib::tvlib` 可继承库依赖、`/STACK:16777216` 以及 Torch、Torch CPU 和 c10 的 `/WHOLEARCHIVE` 链接选项。[Torch 链接实现](../../../../inference/backends/torch/link_stubs.cpp)提供配套桩符号。

默认 `TVLIB_WITH_CUDA=OFF`。开启链接选项不会生成 CUDA 版 DiT 权重或内核。随源码提供的 [DiT 静态实现](dit/aoti_static/README.md)采用 AVX2 或 AVX512，完整合成路径按 CPU 使用。`TVLIB_THREADS` 用于设置线程数，线程池初始化后更改需重新启动进程。
