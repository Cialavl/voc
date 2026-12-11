# tvlib —— 文本生成音频静态库

从 **voc（声匠 · 音色克隆工作台）** 的进程内推理引擎中分离出来的独立 C++ 静态库：
输入一段台词 + 一个音色包，输出 **24 kHz / 16 bit / 单声道 WAV**。

- **只做一件事**：文本 → 音频。不含界面（mkui / ImGui），不含音色包生成流水线（vocsp）。
- **不泄漏实现依赖**：公共头文件里没有 torch / sentencepiece，调用方只看到 Request / Events / Result。
- **/MT 静态 CRT**，Release 配置，产物是 out/lib/tvlib.lib。
- 与 voc 引擎同一套实现（TorchScript + AOTInductor DiT，APG/CFG 采样，VAE 解码），行为一致。

```
       调用方 (GUI / CLI / 服务)
              │  tvlib::Request
              ▼
        tvlib::synthesize()  <- 阻塞，跑在工作线程上
              │   校验 -> 规范化 -> 分块 -> 逐块生成 -> 拼接 -> 写盘
              ▼
        detail::Backend（纯 C++ 接口）
              ▼
        TorchBackend（TorchScript + AOTI）   <- torch / sentencepiece 只出现在这一层
              ▼
        24 kHz WAV
```

## 目录

```
tvlib/
├─ tvlib.ixx               # tvlib.runtime：请求、事件、Engine、Runner 和 synthesize()
├─ src/
│   ├─ tts.cpp             # 一次性 synthesize()：校验、加载、生成
│   ├─ engine.cpp          # 常驻 Engine：按需加载模型 / 只重编码换音色
│   ├─ runner.cpp          # 后台线程封装
│   ├─ detail/             # 引擎内部（不对外暴露）
│   │   ├─ detail_api.ixx             # 内部后端、音频与文本处理接口
│   │   ├─ synthesis.ixx/.cpp           # 用已加载的后端跑一次生成（分块/采样/写盘）
│   │   ├─ torch_backend_models.cpp   # load_models / load_voice / 分块
│   │   ├─ torch_backend_sample.cpp   # ODE 采样 + VAE 解码
│   │   ├─ audio_io.cpp            # WAV 写出 + 尾部静音裁剪
│   │   └─ text_norm.cpp           # 台词规范化 + 时长估计
│   └─ support/            # 库内部支撑层（UTF-8 路径 / 文本编解码）
├─ cmake/tvlibConfig.cmake.in   # find_package(tvlib) 的包配置模板
├─ tools/tv_demo.cpp       # 示例 + 自检（--selftest / --repeat 验证常驻）
├─ out/                    # 构建产物（不入库）
└─ CMakeLists.txt
```
## 构建

```powershell
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build --config Release --parallel 16
```

- 生成器：Ninja（CMake 4.5+、MSVC x64 开发者终端）。配置只保留 `Release` 与 `RelWithDebInfo`（第三方 /MT 静态包没有 /MTd 版本，Debug 会 CRT 冲突）。
- 单独构建静态库可运行 `cmake --build out/build --config Release --target tvlib --parallel 16`。
- 产物：`out/lib/tvlib.lib`；示例程序 `out/bin/tv_demo.exe`。

不用 preset 时等价于：

```powershell
cmake -S . -B out/build/tvlib -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build/tvlib --config Release
```

## 依赖

全部来自 `C:\Cpp_Libs`（include + lib 直接引用，无 conan 痕迹），每个路径都能用 `-D<变量>=<路径>` 覆盖：

| 缓存变量 | 默认值 |
|---|---|
| `CPP_LIBS_ROOT` | `C:/Cpp_Libs/mt/Release` |
| `LIBTORCH_ROOT` | `<CPP_LIBS_ROOT>/libtorch` |
| `CUDA_LIB_DIR` | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/lib/x64` |
| `ONEMPI_LIB_DIR` | `C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib` |

链接的第三方库：libtorch（torch / torch_cpu / torch_cuda / c10 / c10_cuda / dnnl / kineto / ...）、
sentencepiece、Boost.Locale、OpenBLAS、CUDA 静态库、Intel OpenMP（libiomp5md）。

## 用法

### 1. 直接调 synthesize()（默认带模型缓存）

```cpp
import std;
import tvlib.runtime;

tvlib::Request req;
req.models_dir = "exported_models/longcat_3.5b";
req.voice_dir  = "audio_text/voices/爱莉希雅_一般_平常";
req.text       = "今天天气真好。";
req.out_wav    = "out/output_audio/demo.wav";

tvlib::Result r1 = tvlib::synthesize(req, events);   // 第一次：加载模型（几十秒）
req.text = "第二句话。";
tvlib::Result r2 = tvlib::synthesize(req, events);   // 第二次：直接复用，几秒

tvlib::release_cache();                              // 想立刻回收内存时调用
```

- 缓存键是 `models_dir` + `encoder` + `voice_dir`：三者不变就不会重复加载；换音色只重新编码参考音。
- 并发调用会被串行化（推理本身是重负载，多线程同时调只会互相拖慢）。
- 想每次冷启动做基准测试：`tvlib::set_cache_enabled(false)`。

### 2. 显式掌控生命周期：Engine

```cpp
import std;
import tvlib.runtime;

tvlib::Engine engine;
engine.load(models_dir, voice_dir, events);           // 显式加载一次，返回 Status
req.text = "第一句。";  engine.generate(req, events);   // 复用
req.text = "第二句。";  engine.generate(req, events);   // 复用
engine.load(models_dir, other_voice, events);        // 换音色：只重编码参考音
engine.unload();                                       // 手动释放
```

- `generate()` 不会偷偷加载：模型/音色不匹配会返回错误，逼你先 `load()`（`synthesize()` 才会按需自动加载）。
- Engine 不是线程安全的；后台执行用 `tvlib::Runner`（内部持有一个 Engine）。
### 2. 一次性生成（阻塞，每次重新加载模型）

```cpp
import std;
import tvlib.runtime;

tvlib::Request req;
req.models_dir = "exported_models/longcat_3.5b";          // 模型根目录
req.voice_dir  = "audio_text/voices/爱莉希雅_一般_平常";    // 音色包目录
req.text       = "今天天气真好，我们一起出去走走吧。";      // UTF-8，未规范化（库内部会清洗）
req.out_wav    = "out/output_audio/demo.wav";
req.steps      = 32;      // 32 为实测最优；4~8 可用于冒烟
req.guidance   = 4.0f;
req.use_apg    = true;    // false = 经典 CFG

tvlib::Events events;
events.log    = [](tvlib::Level level, std::string_view line) { /* 一行日志 */ };
events.stage  = [](tvlib::Stage stage) { /* 阶段切换 */ };
events.step   = [](int step, int total, double seconds) { /* 采样进度 */ };
events.plan   = [](int chunks, double total_seconds) { /* 分段计划：几段 / 预计音频总时长 */ };
events.chunk  = [](int index, int count, double seconds) { /* 每段开始（index 从 1 起） */ };
events.saved  = [](std::string_view wav, double seconds) { /* 落盘回调 */ };

const tvlib::Result result = tvlib::synthesize(req, events);   // 阻塞：放到工作线程上调用
if (!result.ok) {
    // result.error 里是错误说明；异常一律折成返回值，不会抛给调用方
}
```

> 只生成一次用 `synthesize()` 即可；**连续生成请用上面的 Engine**，否则每次都要重付几十秒的模型加载。

### 3. 后台线程 + 事件队列

```cpp
import std;
import tvlib.runtime;

tvlib::Runner runner;
if (!runner.start(req)) { /* 已在运行 */ }

while (running) {
    for (const auto& event : runner.drain()) {
        switch (event.kind) {
        case tvlib::Event::Kind::Log:      /* event.level, event.text */ break;
        case tvlib::Event::Kind::Stage:    /* event.stage */ break;
        case tvlib::Event::Kind::Step:     /* event.step / event.total / event.seconds */ break;
        case tvlib::Event::Kind::Plan:     /* event.chunks / event.seconds = 预计总时长 */ break;
        case tvlib::Event::Kind::Chunk:    /* event.chunk / event.chunks / event.seconds */ break;
        case tvlib::Event::Kind::Saved:    /* event.text = wav 路径 */ break;
        case tvlib::Event::Kind::Finished: /* event.ok / event.cancelled */ break;
        }
    }
    // 主线程处理其它事情 ...
}
```

`Runner::cancel()` 是协作式取消：在下一个采样步结束时退出（每步数秒），不会强杀线程。

### 4. 命令行示例 / 自检

```powershell
# 不加载模型：验证文本规范化、UTF-8 计数、WAV 写出、静音裁剪
out\bin\tv_demo.exe --selftest

# 真实生成（模型与音色包路径与 voc 一致）
out\bin\tv_demo.exe --models ..\voc\exported_models\longcat_3.5b `
                    --voice  ..\voc\audio_text\voices\爱莉希雅_一般_平常 `
                    --text   "今天天气真好，我们一起出去走走吧。" `
                    --out    out\output_audio\demo.wav --steps 8
```

## 输入数据要求

| 路径 | 必需文件 |
|---|---|
| `models_dir` | `text_encoder.pt`、`vae_decoder.pt`、`<encoder>`（默认 `vae_encoder.pt`）、`umt5_spiece.model`、一个 `dit_lt*_pkg/` 目录（AOT 包，含 `shape.txt` 和 `*_weights.blob`；`.pyd` 已不再加载） |
| `voice_dir` | `profile.pt`（含 `prompt_wav` / `prompt_dur`）、`source.txt`（参考台词，UTF-8） |

路径一律 UTF-8，中文路径直接可用（内部转宽字符 API）。

## 链接要求（消费方必读）

静态库不带链接参数，链进 exe 时必须满足 libtorch 的静态链接约束：

1. **/MT**：`set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")`，不允许 `/MD`、`/MTd`（CRT 冲突）。
2. **全量归档**：`/WHOLEARCHIVE:torch.lib`、`torch_cpu.lib`、`c10.lib`
   （**默认 CPU-only**：不链 `torch_cuda/c10_cuda/cudart/cublas/...`，exe 启动不依赖 CUDA DLL；
   需要 CUDA 时开 `-DTVLIB_WITH_CUDA=ON`，会额外加 `torch_cuda/c10_cuda` 的 /WHOLEARCHIVE 与 CUDA 静态库）。
3. **大栈**：`/STACK:16777216`（模型图与采样时局部对象较大）。
4. `tvlib.lib` 编入了 Torch 后端的 CUPTI、`fmt::vwindows_error` 和 mimalloc 补丁，CPU 构建还提供 CUDA Runtime 桩。[链接实现](../../../backends/torch/link_stubs.cpp)
   因此**不要**再链 `mimalloc.lib`、`cupti64_*.lib`、`fmt.lib`。
5. `TVLIB_WITH_CUDA`（CMake cache，默认 `OFF`）：只影响链接，不影响 CPU 推理代码。

### 用 CMake（推荐）

```cmake
add_subdirectory(path/to/tvlib)
target_link_libraries(my_app PRIVATE tvlib::tvlib)
```

`tvlib::tvlib` 已经 PUBLIC 带上了 libtorch 的 include / lib 目录与全部第三方静态库；
上面那 3 条链接参数挂在 `tvlib` 的 INTERFACE 上，消费方只要链 `tvlib::tvlib` 就自动带上，不需要记第二个目标。

### 直接链 tvlib.lib

把上面那 3 条参数原样加到 exe 的链接命令行，并按 `CMakeLists.txt` 中
`tvlib_deps` 的 include / lib 目录与库列表补齐第三方依赖。

## 运行时依赖（DLL）

**默认 CPU-only 构建（`TVLIB_WITH_CUDA=OFF`）**：exe 启动**不需要任何 CUDA DLL**，动态依赖只有两个 OpenMP 运行时：

| DLL | 来源 | 说明 |
|---|---|---|
| `libiomp5md.dll` | Intel oneAPI（`compiler\latest\bin`） | torch 内部 OpenMP |
| `VCOMP140.DLL` | VC++ 2015-2022 运行库（`%WINDIR%\System32`） | torch_cpu 的 MSVC `/openmp` 部分 |

运行时可从可执行文件同目录或系统搜索路径加载 OpenMP。工作台的 `voc_package` 目标会打包已放在 `out/bin/` 的 `libiomp5md.dll`。目标机也可以使用已安装的 OpenMP 运行库。
不需要 `cudnn64_9 / cublas64_13 / cublasLt64_13 / cufft64_12 / cusparse64_12 / cusolver64_12 / nvrtc64_130_0`，
也不需要 `torch_cpu.dll / c10.dll`（AOTI DiT 已静态编入）。

> 若用 `-DTVLIB_WITH_CUDA=ON`（需要 CUDA 能力时才用），才会恢复上表之外的那些 CUDA DLL 依赖；
> 装 CUDA 的机器要保证 `CUDA\v13.3\bin`、cuDNN、Intel oneAPI 的 bin 在 PATH 上。

### AOT 模型只走内编静态路径（不加载 .pyd、不依赖 `torch_cpu.dll`）

`dit/aoti_static/` 下由导出包生成的 `*.wrapper.cpp` / `*.kernel.cpp` **无条件编进 `tvlib.lib`**，
DiT 直接走进程内 AOTI C ABI：**运行时不加载 `.pyd`，也不需要 `torch_cpu.dll` / `c10.dll`**
（不用再把 libtorch 的 lib 目录加 PATH，也没有 `VOC_TORCH_DLL_DIR` 之类的配置）。
权重仍从模型包里的 `*_weights.blob` 读（约 13.5 GB，加载时拷进模型内部缓冲区）。

- 内编模型固定为 `LT=256 / TL=256`；包尺寸不匹配或 blob 大小对不上会**直接报错**，不会回退动态加载。
- **双 ISA**：AVX512（16 lane）与 AVX2（8 lane）两份 kernel 都编进库，运行期按 CPUID 自动选
  （默认 AVX512，回退 AVX2，最低要求 AVX2；`VOC_CPU_ISA=avx512|avx2` 可强制）。
  两份 kernel 必须带 `-DCPU_CAPABILITY=AVX512` / `-DCPU_CAPABILITY=AVX2` 编译，原因见
  `dit/aoti_static/README.md`（不加会被链接器折叠成一份 → AVX2 输出 NaN）。
- 重新导出模型包后：按 `dit/aoti_static/README.md` 更新生成源码与 blob 字节数，再重新编译。

## 与 voc 的对应关系

voc 直接 `add_subdirectory(backend/inference/models/longcat/longcat_3.5b)` 并链接 `tvlib::tvlib`，推理全部在库里；
`code/src/engine/` 那份旧的动态加载副本已于 2026-11-15 删除。

- 引擎公共接口：`tvlib.ixx`（`import tvlib.runtime;`）
- `text_encoder/` 负责 SentencePiece 分词、token 掩码和文本嵌入，对应模块 `tvlib.longcat.text_encoder`。
- `dit/` 负责静态 AOT 包的选择、权重装载和前向执行。生成的 wrapper、常量、双 ISA 内核和分发位于 `dit/aoti_static/`，编译选项位于 `dit/dit.cmake`。
- `vae/` 负责参考音编码和生成语音解码，对应模块 `tvlib.longcat.vae`。`src/model/` 组合三个组件，处理参考音色、文本规划和采样。
- 推理线程 / 事件队列：`src/runner.cpp`；编排：`src/tts.cpp` / `src/engine.cpp`
- 基础层（UTF-8 路径、文本）：voc 侧仍用 `code/src/core/fsutil.*` / `text.*`（功能等价）
- 线程数环境变量：`TVLIB_THREADS`（兼容旧的 `VOC_THREADS`）
- DiT 内核 ISA：`VOC_CPU_ISA=avx512|avx2`（默认自动）；调试用 `VOC_ISA_OVERRIDE="10=avx2"` 可单 kernel 固定 ISA

## 已知限制

- 仅 Windows / x64 / MSVC；依赖的 /MT 静态 libtorch 不跨平台。
- 每个进程的 torch 线程池只能配置一次（内部 call_once），运行期改线程数需重启进程。
- 首次生成要冷启动加载模型（数秒到数十秒），模型常驻内存直到进程退出。
- 输出固定 24 kHz / 16 bit / 单声道；不提供 in-memory PCM 接口（需要的话可从 detail::audio 扩展）。
