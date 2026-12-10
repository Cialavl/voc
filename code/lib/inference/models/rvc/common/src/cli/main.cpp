// rvc_cli —— RVC C++ 推理命令行
//
//   rvc_cli                                  自检：libtorch 冒烟测试
//   rvc_cli --probe <file.pth>               读取 .pth/.bin 检查点并打印结构
//   rvc_cli --ref <dir>                      读取 Python 参考张量目录
//   rvc_cli convert --model M.pth --input in.wav|in.flac|in.mp3|in.m4a ... --output out.wav [选项]
//
// 示例：
//   rvc_cli convert --model assets/weights/f0G48k_infer.pth \
//       --input in.wav --output out.wav --pitch 0 --protect 0.33
//   rvc_cli convert --model ... --input in.wav --output out.wav --device cuda --fp16 auto
//   rvc_cli convert --help   （各子命令均有 --help；默认值对齐官方 infer/cli.py + webui.py）

#include "rvc/core/audio.hpp"
#include "cli/separate.hpp"
#include "cli/pymss.hpp"
#include "cli/model_package.hpp"
#include "rvc/core/build_info.hpp"
#include "rvc/core/precision.hpp"
#include "rvc/core/utf8_path.hpp"
#include "rvc/index/index.hpp"
#include "rvc/index/index_match.hpp"
#include "rvc/io/audio_encoder.hpp"
#include "rvc/io/checkpoint.hpp"
#include "rvc/io/model_tools.hpp"
#include "rvc/io/reference_tensor.hpp"
#include "rvc/models/dml/ort_dml.hpp"
#include "rvc/models/hubert.hpp"
#include "rvc/models/rmvpe.hpp"
#include "rvc/models/synthesizer.hpp"
#include "rvc/pipeline/offline.hpp"
#ifdef RVC_CLI_WITH_TRAIN
#include "rvc/index/index_naming.hpp"
#include "rvc/index/index_writer.hpp"
#include "rvc/train/dataset.hpp"
#include "rvc/train/official_dataset.hpp"
#include "rvc/train/trainer.hpp"
#endif

#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <ranges>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

void init_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
}

void print_help(std::string_view exe) {
    std::println("用法：{} [命令/选项]", exe);
    std::println("  show-info --model <file.pth>");
    std::println("  package-model --model <音色.pth> [--index <added.index> ...] [--out <分享.zip>]");
    std::println("  change-info --model <file.pth> --info <说明> [--out <file.pth> | --name <文件名>] [--rvc-root <dir>] [--force]");
#ifdef RVC_CLI_WITH_TRAIN
    std::println("  prepare-dataset --rvc-root <dir> --out-dir <dir> (--input <音频> ... | --input-dir <dir> | --speaker-root <dir> | --speaker-manifest <json>)");
    std::println("  preprocess --out-dir <dir> (--input <音频> ... | --input-dir <dir> | --speaker-root <dir> | --speaker-manifest <json>)");
    std::println("      --n-process <N>（0=自动 ceil(cpu/1.5)，1=串行；官方 webui.py:2207-2214）");
    std::println("      --f0-method <rmvpe|pm|none> --sample-rate <32000|40000|48000> --version <v1|v2>");
    std::println("      --input-dir 可加 --recursive（C++ 便利超集；官方不递归）");
    std::println("  extract-f0 --out-dir <dir> [--rvc-root <dir>] [--device cpu|cuda|dml[:N]] [--n-process <N>]");
    std::println("  extract-features --out-dir <dir> --rvc-root <dir> [--device cpu|cuda|dml[:N]] [--n-process <N>]");
    std::println("  prepare-dataset / extract-f0 / extract-features: --feature-devices cuda:0,cuda:1（或 cuda:0,dml:1）");
    std::println("  --pitch-devices 可另选 RMVPE 设备；两份列表均支持 0-0-1 卡号写法");
    std::println("  assemble-dataset --out-dir <dir> [--official-layout] [--config-template <config.json>]");
    std::println("  prepare-dataset / preprocess: --speaker-id <0..109>；prepare-dataset / assemble-dataset: --mute-dir <logs/mute>");
    std::println("      --overwrite（允许重新发布已生成的阶段目录）");
    std::println("  train-model (--manifest <manifest.json> | --filelist <filelist.txt>) --base-model <file.pth> --output <file.pth>");
    std::println("      --epochs <N> --batch-size <N> --learning-rate <rate> --device <cpu|cuda[:N]>");
    std::println("      --devices <0,1> 同步多卡训练，按源项目的长度分桶和 rank 分片");
    std::println("      --checkpoint-dir <dir> --resume <off|auto|on> --save-every <N> --latest --save-weights");
    std::println("      --discriminator-base <pth> --tensorboard-dir <dir> --log-interval <N>");
    std::println("      --seed <N> --max-segments <N> --amp-init-scale <scale> --cache-on-device --no-gan");
    std::println("      AMP 默认按官方 GPU 规则自动（CUDA SM>6.1 且非 16 系且 >=4GiB）；--amp 强制开 / --no-amp 强制关");
    std::println("  train-index (--manifest <manifest.json> | --feature-dir <3_feature*.npy 目录>)");
    std::println("      --out-dir <dir> --name <experiment> [--speaker-manifest <multispeaker_manifest.json>]");
    std::println("      [--version <v1|v2>] [--outside-index-root <dir>]（默认 assets/indices）");
#endif
    std::println("  convert --model <pth> --input <音频> --output <wav> [选项]");
    std::println("      输入支持 wav/flac/mp3/m4a/aac/wma 等（非 WAV 由 Media Foundation 解码；");
    std::println("      WAV 走内置读取器，不依赖 Media Foundation）；输出格式见 --format（默认 16-bit PCM WAV）");
    std::println("      离线变声（模型为 savee 导出的推理 .pth）；详细用法：convert --help");
    std::println("      --hubert-dir <dir>   HuBERT 目录（默认 assets/hubert_base）");
    std::println("      --rmvpe <file>       RMVPE 权重（默认 assets/rmvpe/rmvpe.pt）");
    std::println("      --fcpe <file>        FCPE 模型（默认 assets/fcpe/fcpe.pt，仅 --f0-method fcpe 用）");
    std::println("      --pitch <半音>       移调，默认 0");
    std::println("      --f0-method <rmvpe|pm|fcpe>  音高提取方法，默认 rmvpe（pm = Praat AC，fcpe = torchfcpe 导出图）");
    std::println("      --index <file.index> faiss 索引（added_*.index）；省略时按官方规则自动匹配");
    std::println("      --index-rate <0..1>  索引检索比例，默认 0.75（官方 infer/cli.py:65；0 = 不检索）");
    std::println("      --index-root <dir>   自动匹配的搜索根（默认 <RVC包>/assets/indices、<RVC包>/logs、模型目录）");
    std::println("      --protect <0..0.5>   保护清音/气声，默认 0.33");
    std::println("      --rms-mix <0..1>     响度包络混合，默认 1.0");
    std::println("      --resample-sr <Hz>   输出重采样，默认 0（使用模型采样率）");
    std::println("      --format <wav|flac|mp3|m4a>  输出格式（默认按输出扩展名推断，再缺省 wav）");
    std::println("      --wav-bits <16|24|32f>      WAV 位深（默认 16；24=PCM，32f=IEEE float）");
    std::println("      --bitrate <kbps>            MP3/M4A 码率（默认 192，32-512）");
    std::println("      --sid <int>          多说话人 ID，默认 0（有 speaker_info 时默认取最小声明 ID）");
    std::println("      --device <auto|cpu|cuda[:N]|dml[:N]> 推理设备，默认 auto（合格 CUDA → DirectML → CPU）；");
    std::println("                         dml = ONNX Runtime DirectML 第三后端，三网络走 ORT，其余 torch CPU）");
    std::println("      --onnx-dir <dir>     DML ONNX 资产根（默认 <RVC包>/assets/onnx；见 convert --help）");
    std::println("      --dml-ort-dll <dll>  DML 用 onnxruntime.dll（默认自动搜索；也可 env RVC_DML_ORT_DLL）");
    std::println("      --on-fallback cpu|error  DML 不可用时：error=报错退出（默认）/ cpu=回退 torch CPU + warn");
    std::println("      --fp16 <auto|on|off> fp16 三态，默认 auto = 官方 GPU 规则（sm>6.1 且显存+0.4>=4GiB）");
    std::println("      --half               --fp16 on 的旧别名（必须配合 --device cuda；CPU/DML 不支持）");
    std::println("      --seed <int>         固定 torch 随机种子（默认为不设置；fp16/fp32 对拍用）");
    std::println("      --x-pad/--x-query/--x-center/--x-max <n>  覆盖对应切段参数（其余使用自动档位）");
    std::println("      --out-dir <dir>      批处理输出目录（--input 为目录时；不给则用 --output 目录）");
    std::println("      --recursive          --input 为目录时递归子目录（输出保留相对子目录结构）");
    std::println("      --overwrite          输出已存在时覆盖（默认中止整批）");
    std::println("      批处理命名：<stem>.<格式>，同名结果按批次顺序覆盖；");
    std::println("      全部成功 exit 0，任一文件失败 exit 1（失败不中断其余文件）");
    std::println("      --list-speakers      仅列出模型说话人信息（只需 --model，不转换）");
    std::println("  --list-speakers --model <file.pth>  列出模型说话人（speaker_info/emb_g）");
    std::println("  merge --model-a <a.pth> --model-b <b.pth> --out <c.pth> [选项]");
    std::println("      官方模型融合：weight = alpha × A + (1-alpha) × B（half；config 取 A）");
    std::println("      --alpha <0..1>       插值比例，默认 0.5");
    std::println("      --version <v1|v2>   校验/覆盖版本（默认取 A/结构推断）");
    std::println("      --sr <48k|48000>    校验/覆盖采样率");
    std::println("      --f0 <0|1>          校验/覆盖 f0");
    std::println("      --info <text>       输出 info 字段（默认空）");
    std::println("      --force             输出已存在时覆盖");
    std::println("  extract-small --model <x.pth> --out <y.pth> [选项]");
    std::println("      官方提取小模型：去 enc_q、half、按 process_ckpt 硬编码 config 重写");
    std::println("      --sr <48k|40k|32k>  目标采样率（默认从权重推断）");
    std::println("      --version <v1|v2>   目标版本（默认从权重推断）");
    std::println("      --f0 <0|1>          目标 f0（默认从 NSF 结构推断）");
    std::println("      --info <text>       输出 info 字段（默认官方中文文案）");
    std::println("      --no-half           写 fp32 权重（调试用；官方固定 half）");
    std::println("      --force             输出已存在时覆盖");
    std::println("  separate --input <文件/目录> --out-dir <目录> (--preset <ID> | --model <.ckpt> [--config <.yaml>])");
    std::println("      官方 PyMSS 5 预设 / 自定义 Roformer 的人声伴奏分离（C++ 自加 CLI 入口）");
    std::println("  pymss list|info|infer|ensemble 模型目录、音源分离和音轨集成");
    std::println("  show-info --model <pth> / change-info --model <pth> --info <文本> [--out <pth> | --name <文件名>] [--force]");
    std::println("      官方 process_ckpt.show_info / change_info 的 C++ 等价（模型四字段说明）");
    std::println("  dml-probe --model <pth> --input <音频> [--onnx-dir <dir>] [--dml-ort-dll <dll>]");
    std::println("      模块级数值自检：LibTorch CPU 参考 vs ONNX Runtime DML 会话（HuBERT/RMVPE/net_g）");
    std::println("  --probe <file.pth>       读取 .pth/.bin 检查点并打印结构");
    std::println("  --probe-formats          探测 Media Foundation FLAC/MP3/M4A 编码器并退出");
    std::println("  --ref <dir>              读取 Python 参考张量目录");
    std::println("  --help                   显示帮助");
}

// ============================================================================
// 子命令帮助（官方 infer/cli.py 的 argparse --help 语义：打印并 exit 0）
// ============================================================================

void print_convert_help(std::string_view exe) {
    std::println("用法：{} convert --model <pth> --input <音频|目录> --output <输出> [选项]", exe);
    std::println("      官方 infer/cli.py 的 C++ 等价（单文件 / 目录批处理）。");
    std::println("");
    std::println("输入 / 输出：");
    std::println("  --input <file|dir>   音频文件（wav 内置读取；flac/mp3/m4a/aac/wma/mp4 由");
    std::println("                       Windows Media Foundation 解码）；目录 = 批处理");
    std::println("  --output <file|dir>  单文件输出路径，或已存在的目录（此时输出 <stem>_rvc.<ext>）");
    std::println("  --out-dir <dir>      批处理输出目录（--input 为目录时）");
    std::println("  --recursive          --input 为目录时递归子目录（输出保留相对结构）");
    std::println("  --overwrite          输出已存在时覆盖（默认跳过并计入 skipped）");
    std::println("");
    std::println("模型 / 资源：");
    std::println("  --model <pth>        必填：savee 推理模型（官方 assets/weights/*.pth）");
    std::println("  --hubert-dir <dir>   HuBERT 目录，默认 assets/hubert_base（同时用于推导 RVC 包根）");
    std::println("  --rmvpe <file>       RMVPE 权重，默认 assets/rmvpe/rmvpe.pt（--f0-method rmvpe）");
    std::println("  --fcpe <file>        FCPE 图，默认 assets/fcpe/fcpe.pt（--f0-method fcpe）");
    std::println("  --sid / --speaker-id <int>  说话人 ID（默认 0；模型声明 speaker_info 时默认最小声明 ID）");
    std::println("");
    std::println("推理参数（默认值对齐官方 webui.py 单次推理 / infer/cli.py：");
    std::println("  --pitch <半音>       变调，默认 0（官方 Number 无范围上限）");
    std::println("  --f0-method <m>      音高提取：rmvpe（默认）/ pm（Praat AC）/ fcpe（torchfcpe 图）");
    std::println("  --index-rate <0..1>  索引检索占比，默认 0.75（官方默认）；0 = 不使用索引");
    std::println("  --index <file>       显式 faiss 索引（added_*.index）；文件名含 trained 时自动换成 added");
    std::println("                       省略时自动匹配（官方 get_index_path_from_model 规则）：");
    std::println("                       模型名剥掉 _e<N>_s<N> 得 experiment，在 <RVC包>/assets/indices、");
    std::println("                       <RVC包>/logs、模型目录里找 experiment 的 added_*[_spkid<N>].index；");
    std::println("                       找不到则 exit 2（--index-rate 0 关闭检索）");
    std::println("  --index-root <dir>   覆盖自动匹配的搜索根（默认由 --hubert-dir 推导）");
    std::println("  --protect <0..0.5>   清辅音保护，默认 0.33（官方 0..0.5）");
    std::println("  --rms-mix / --rms-mix-rate <0..1>  响度包络混合，默认 1.0（官方 CLI 1.0；WebUI 单次默认 0.25）");
    std::println("  --resample-sr <Hz>   输出重采样，默认 0（使用模型采样率；官方要求 0 或 >=16000）");
    std::println("");
    std::println("设备 / 精度：");
    std::println("  --device <cpu|cuda[:N]|dml[:N]>  推理设备，默认 cpu（CUDA 需要 CUDA 构建 + 驱动）");
    std::println("                   dml = DirectML 第三后端（官方 configs/config.py:89-128 的等价实现）：");
    std::println("                   HuBERT/RMVPE 网络/net_g 前向走 ONNX Runtime DML EP，其余 DSP/索引/后处理");
    std::println("                   仍是 CPU 上的 torch 实现；固定 fp32（官方 DML 口径）");
    std::println("  --onnx-dir <dir> DML ONNX 资产根目录（默认 <RVC包>/assets/onnx）。布局：");
    std::println("                   <dir>/hubert.onnx、<dir>/rmvpe.onnx、<dir>/<模型名>/net_g.onnx；");
    std::println("                   net_g 必须从当前 --model 的同一个 .pth 导出（meta.json 会校验签名）");
    std::println("  --dml-ort-dll <dll>  onnxruntime.dll 绝对路径（默认依次搜索：环境变量 RVC_DML_ORT_DLL →");
    std::println("                   exe 同目录 → <RVC包>/assets/onnx → <onnx-dir> → 系统；需 DirectML 1.20.x）");
    std::println("  --on-fallback cpu|error  DML 资产/ORT 不可用时：error=报错退出（默认）；cpu=回退 torch CPU 并 warn");
    std::println("  --fp16 <auto|on|off>     fp16 三态，默认 auto：按官方 configs/config.py:21-44 规则");
    std::println("                           （显存+0.4>=4GiB 且 sm>6.1 → fp16；sm==6.1 / GTX16 系 → fp32）");
    std::println("                           on = 强制 fp16（仅 CUDA），off = 强制 fp32；DML 恒 fp32（on 非法）");
    std::println("  --half               --fp16 on 的旧别名（保留兼容）");
    std::println("  --seed <int>         固定 torch RNG（默认不设；fp16/fp32 对拍、批处理逐文件重置）");
    std::println("  --x-pad/--x-query/--x-center/--x-max <n>  显式切段分档（默认按精度/显存自动）");
    std::println("");
    std::println("输出格式：");
    std::println("  --format <wav|flac|mp3|m4a>  默认按输出扩展名推断，再缺省 wav");
    std::println("  --wav-bits <16|24|32f>       WAV 位深（默认 16）");
    std::println("  --bitrate <kbps>             MP3/M4A 码率（默认 192，32-512）");
    std::println("");
    std::println("其他：");
    std::println("  --list-speakers      只列模型说话人并退出（只需 --model）");
    std::println("  --help, -h           显示本帮助");
    std::println("");
    std::println("示例：");
    std::println("  {} convert --model assets/weights/Ako_v2_48k.pth --input in.wav --output out.wav", exe);
    std::println("  {} convert --model ... --input in.wav --output out.wav --device cuda --fp16 auto", exe);
    std::println("  {} convert --model ... --input in_dir --out-dir out_dir --recursive --seed 42", exe);
}

void print_merge_help(std::string_view exe) {
    std::println("用法：{} merge --model-a <a.pth> --model-b <b.pth> --out <c.pth> [选项]", exe);
    std::println("      官方 train/process_ckpt.py::merge（WebUI「模型融合」）的 C++ 等价：");
    std::println("      weight = alpha × A + (1-alpha) × B（逐张量 float32 插值，输出去 enc_q + fp16）。");
    std::println("  --alpha <0..1>       插值比例，默认 0.5（0 = 全 B，1 = 全 A）");
    std::println("  --version <v1|v2>    校验/覆盖版本（默认取 A 的 metadata 或结构推断）");
    std::println("  --sr <48k|48000>     校验/覆盖采样率");
    std::println("  --f0 <0|1>           校验/覆盖 f0");
    std::println("  --info <text>        输出 info 字段（默认空）");
    std::println("  --force              输出已存在时覆盖（默认拒绝）");
    std::println("  --help, -h           显示本帮助");
}

void print_extract_help(std::string_view exe) {
    std::println("用法：{} extract-small --model <x.pth> --out <y.pth> [选项]", exe);
    std::println("      官方 train/process_ckpt.py::extract_small_model（WebUI「提取小模型」）的 C++ 等价：");
    std::println("      去 enc_q、权重转 fp16、按官方硬编码 config 表重写（48k/40k/32k × v1/v2）。");
    std::println("  --sr <48k|40k|32k>   目标采样率（默认从权重结构推断）");
    std::println("  --version <v1|v2>    目标版本（默认从权重推断）");
    std::println("  --f0 <0|1>           目标 f0（默认从 NSF 结构推断）");
    std::println("  --info <text>        输出 info 字段（默认官方中文文案）");
    std::println("  --no-half            写 fp32 权重（调试用；官方固定 half）");
    std::println("  --force              输出已存在时覆盖（默认拒绝）");
    std::println("  --help, -h           显示本帮助");
}

void print_model_info_help(std::string_view exe, bool change) {
    if (!change) {
        std::println("用法：{} show-info --model <file.pth>", exe);
        std::println("      官方 train/process_ckpt.py::show_info：打印模型说明、采样率、音高引导、版本。");
        std::println("  --help, -h           显示本帮助");
        return;
    }
    std::println("用法：{} change-info --model <file.pth> --info <说明> [--out <file.pth> | --name <文件名>] [--rvc-root <dir>] [--force]", exe);
    std::println("      官方 train/process_ckpt.py::change_info：改 info 后重写检查点（保留权重与其它字段）。");
    std::println("  --model <pth>        源模型");
    std::println("  --out <pth>          输出路径（默认拒绝覆盖已存在文件，--force 覆盖）");
    std::println("  --name <文件名>      存入项目 assets/weights，默认使用源文件名并替换同名权重");
    std::println("  --info <text>        新的模型说明");
    std::println("  --force              输出已存在时覆盖");
    std::println("  --help, -h           显示本帮助");
}

int run_smoke() {
    std::println("[rvc_cpp] {}", rvc::build_summary());
    auto x = torch::arange(12, torch::kFloat32).reshape({3, 4});
    auto y = torch::matmul(x, x.t());
    const double sum = y.sum().item<double>();
    std::println("[smoke] matmul 3x4 x 4x3 -> sum={:.4f}", sum);
    if (std::abs(sum - 1134.0) > 1e-6) {
        std::println(stderr, "[smoke] FAILED: unexpected sum {:.6f}", sum);
        return 1;
    }
    std::println("[smoke] OK");
    return 0;
}

int probe(const std::filesystem::path& path) {
    const auto started = std::chrono::steady_clock::now();
    auto checkpoint = rvc::io::load_checkpoint(path);
    if (!checkpoint) {
        std::println(stderr, "[probe] 失败：{}", checkpoint.error());
        return 1;
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
    std::println("[probe] {}（耗时 {:.0f} ms）", path.string(), elapsed_ms);
    std::println("[probe] 顶层键（{}）：", checkpoint->top_level_keys.size());
    for (const auto& key : checkpoint->top_level_keys) {
        std::string detail;
        if (key == "weight") {
            detail = std::format("{} 个张量", checkpoint->weight.size());
        } else if (key == "config") {
            detail = std::format("{} 项", checkpoint->config.size());
        } else if (auto it = checkpoint->metadata.find(key); it != checkpoint->metadata.end()) {
            detail = it->second.debug();
        }
        std::println("  - {:<12} {}", key, detail);
    }
    std::string config_text;
    for (size_t i = 0; i < checkpoint->config.size(); ++i) {
        if (i) config_text += ", ";
        config_text += checkpoint->config[i].debug();
    }
    std::println("[probe] config = [{}]", config_text);

    std::vector<std::string> names;
    names.reserve(checkpoint->weight.size());
    for (const auto& entry : checkpoint->weight) {
        names.push_back(entry.first);
    }
    std::ranges::sort(names);
    std::println("[probe] weight 前 8 项：");
    for (size_t i = 0; i < std::min<size_t>(names.size(), 8); ++i) {
        const auto& tensor = checkpoint->weight.at(names[i]);
        std::println("  {:<44} {:<20} {}", names[i], rvc::io::format_shape(tensor),
                     c10::getScalarTypeAbbr(tensor.scalar_type()));
    }
    const size_t checksum_count = std::min<size_t>(names.size(), 3);
    for (size_t i = 0; i < checksum_count; ++i) {
        const auto& tensor = checkpoint->weight.at(names[i]);
        const auto values = tensor.to(torch::kFloat64);
        std::println("[checksum] {:<40} sum={:.6f} mean={:.9f}", names[i],
                     values.sum().item<double>(), values.mean().item<double>());
    }
    std::println("[probe] OK");
    return 0;
}

int ref_dump(const std::filesystem::path& dir) {
    auto refs = rvc::io::load_reference_set(dir);
    if (!refs) {
        std::println(stderr, "[ref] 失败：{}", refs.error());
        return 1;
    }
    std::vector<std::string> names;
    names.reserve(refs->tensors.size());
    for (const auto& entry : refs->tensors) {
        names.push_back(entry.first);
    }
    std::ranges::sort(names);
    std::println("[ref] {}：{} 个张量", dir.string(), names.size());
    for (const auto& name : names) {
        const auto& tensor = refs->at(name);
        std::println("  {:<24} {:<20} {}", name, rvc::io::format_shape(tensor),
                     c10::getScalarTypeAbbr(tensor.scalar_type()));
    }
    return 0;
}

// ============================================================================
// --list-speakers：只读 .pth 元数据（官方 infer/cli.py::load_model_metadata 语义）
// ============================================================================

/// 读取顶层元数据：官方 ckpt.get(key, default) 语义（缺失/类型不符时用默认值）。
std::string checkpoint_string(const rvc::io::Checkpoint& checkpoint, std::string_view key,
                              std::string_view fallback) {
    const auto it = checkpoint.metadata.find(std::string(key));
    if (it == checkpoint.metadata.end() || !it->second.is_string()) {
        return std::string(fallback);
    }
    return it->second.as_string();
}

int64_t checkpoint_integer(const rvc::io::Checkpoint& checkpoint, std::string_view key,
                           int64_t fallback) {
    const auto it = checkpoint.metadata.find(std::string(key));
    if (it == checkpoint.metadata.end()) {
        return fallback;
    }
    if (it->second.is_int()) {
        return it->second.as_int();
    }
    if (it->second.is_double()) {
        return static_cast<int64_t>(it->second.as_double());
    }
    return fallback;
}

/// config[-1] 是目标采样率（savee 的 config 最后一项）。
int64_t checkpoint_sample_rate(const rvc::io::Checkpoint& checkpoint) {
    if (checkpoint.config.empty()) {
        return 0;
    }
    const auto& last = checkpoint.config.back();
    if (last.is_int()) {
        return last.as_int();
    }
    if (last.is_double()) {
        return static_cast<int64_t>(last.as_double());
    }
    return 0;
}

/// 打印模型说话人：有 speaker_info 时逐行 "  <id>\t<name>"，否则回退 emb_g 行数区间。
int run_list_speakers(const std::filesystem::path& model_path) {
    auto checkpoint = rvc::io::load_checkpoint(model_path);
    if (!checkpoint) {
        std::println(stderr, "[list-speakers] 读取模型失败：{}", checkpoint.error());
        return 1;
    }
    const std::string version = checkpoint_string(*checkpoint, "version", "v1");
    const int64_t sr = checkpoint_sample_rate(*checkpoint);
    const int64_t f0 = checkpoint_integer(*checkpoint, "f0", 1);
    std::println("模型：{} | version={} sr={} f0={}", model_path.string(), version, sr, f0);

    const int64_t n_spk = rvc::io::speaker_count(*checkpoint);
    const auto speakers = rvc::io::parse_speaker_info(*checkpoint, n_spk);
    if (!speakers.empty()) {
        std::println("speakers ({}):", speakers.size());
        for (const auto& entry : speakers) {
            std::println("  {}\t{}", entry.id, entry.name);
        }
    } else if (n_spk > 0) {
        std::println("speakers: 0-{}（无 speaker_info，按 emb_g 行数推断）", n_spk - 1);
    } else {
        std::println("speakers: 0（无 speaker_info，且缺少 emb_g.weight 行数，无法推断）");
    }
    return 0;
}

struct ConvertOptions {
    std::filesystem::path model;
    std::filesystem::path index;
    std::filesystem::path input;
    std::filesystem::path output;
    std::string hubert_dir = "assets/hubert_base";
    std::string rmvpe_path = "assets/rmvpe/rmvpe.pt";
    std::string fcpe_path = "assets/fcpe/fcpe.pt";
    int64_t pitch = 0;
    std::string f0_method = "rmvpe";
    /// 官方 WebUI 单次推理 / infer/cli.py 默认 0.75（webui.py:1916-1922、infer/cli.py:65）。
    float index_rate = 0.75F;
    float protect = 0.33F;
    float rms_mix = 1.0F;
    int resample_sr = 0;
    int64_t sid = 0;
    bool sid_explicit = false;   // 用户是否显式给了 --sid（有 speaker_info 时默认取最小声明 ID）
    std::string device = "auto";
    /// DirectML 第三后端（--device dml[:N]）：ONNX Runtime DML EP 跑三网络，其余仍 torch CPU。
    std::filesystem::path onnx_dir;      // --onnx-dir：ONNX 资产根（空 = <RVC包>/assets/onnx）
    std::filesystem::path dml_ort_dll;   // --dml-ort-dll：显式 onnxruntime.dll（空 = 自动搜索）
    std::string on_fallback = "error";   // --on-fallback cpu|error：DML 不可用时的行为
    /// --fp16 三态（默认 auto = 官方 configs/config.py:21-44 的 GPU 规则）；--half 是 on 的旧别名。
    std::string precision = "auto";
    bool half = false;           // 兼容旧 --half：等价 --fp16 on（CPU 不支持；必须配合 --device cuda）
    std::filesystem::path index_root;  // --index-root：覆盖自动匹配的搜索根（空 = 由 --hubert-dir 推导）
    bool index_root_explicit = false;
    bool list_speakers = false;  // 仅列出说话人并退出（只需 --model）
    int64_t seed = -1;           // >=0 时在推理前 torch::manual_seed（复现/对拍用）
    // 显式切段分档（>0 生效；用于 fp16/fp32 同分档对拍；默认按精度自动选）
    int64_t x_pad = 0;
    int64_t x_query = 0;
    int64_t x_center = 0;
    int64_t x_max = 0;
    // —— 目录批处理（对齐官方 infer/cli.py 的 directory/recursive/overwrite 语义）——
    bool recursive = false;      // --input 为目录时递归扫描子目录（输出保留相对子目录结构）
    bool overwrite = false;      // 输出已存在时是否覆盖；默认中止整批
    std::filesystem::path out_dir;  // 可选：批处理输出目录（等价于把 --output 当目录用）
    bool out_dir_explicit = false;
    // —— 输出格式（task-33，对齐官方 infer/cli.py --format wav/flac/mp3/m4a）——
    std::string format;          // 空 = 按输出扩展名推断（再缺省 wav）
    int wav_bits = 16;           // 16 / 24 / 32(float)；仅 --format wav 生效
    bool wav_bits_explicit = false;
    int bitrate_kbps = 192;      // mp3/m4a 目标码率
};

/// 一个批处理任务：输入文件 → 输出文件（格式由 format 决定）。
struct ConvertJob {
    std::filesystem::path input;
    std::filesystem::path output;
    rvc::io::AudioFormat format = rvc::io::AudioFormat::Wav;
};

/// CLI 批处理支持的输入扩展名（与 audio_decode/voc 变声页一致）。
bool is_supported_batch_input(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return ext == ".wav" || ext == ".wave" || ext == ".flac" || ext == ".mp3" || ext == ".m4a" ||
           ext == ".aac" || ext == ".wma" || ext == ".mp4";
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.c_str()), text.size());
}

/// 从 --hubert-dir 推导 RVC 包根（用于自动匹配索引的官方默认根 assets/indices、logs）：
///   <root>/assets/hubert_base → <root>；默认相对路径 assets/hubert_base → "."（当前目录）。
/// 其它形态（自定义 HuBERT 目录）返回空 path，表示只扫描模型所在目录。
std::filesystem::path rvc_root_from_hubert_dir(const std::string& hubert_dir) {
    std::filesystem::path directory = rvc::core::utf8_path(hubert_dir).lexically_normal();
    bool matched = false;
    if (directory.filename() == "hubert_base") {
        directory = directory.parent_path();
        matched = true;
    }
    if (directory.filename() == "assets") {
        directory = directory.parent_path();
        matched = true;
    }
    if (!matched) {
        return {};
    }
    return directory.empty() ? std::filesystem::path(".") : directory;
}

/// prod(config.upsample_rates)：net_g 图签名里的上采样乘积（48k 通常 480）。
int64_t synthesizer_upsample_product(const rvc::models::SynthesizerConfig& config) {
    int64_t product = 1;
    for (const int64_t rate : config.upsample_rates) {
        product *= rate;
    }
    return product;
}

/// 收集批处理任务（对齐官方 infer/cli.py::collect_jobs 的语义并补充命名规则）：
///   * --input 文件：--output 是文件 → 原样；--output 是已存在目录/--out-dir → <dir>/<stem>_rvc.wav；
///   * --input 目录：--out-dir 或 --output 作为输出目录（自动创建）；文件名 <stem>.<格式>，
///     --recursive 时保留相对子目录结构。
///   * 裸 --output 且 input 为目录时按目录处理（若它已存在且是普通文件 → 报错）。
std::expected<std::vector<ConvertJob>, std::string> collect_convert_jobs(const ConvertOptions& options) {
    std::error_code error_code;
    if (!std::filesystem::exists(options.input, error_code)) {
        return std::unexpected("输入不存在：" + path_to_utf8(options.input));
    }
    if (options.out_dir_explicit && !std::filesystem::is_directory(options.input, error_code)) {
        return std::unexpected("--out-dir 只能与目录形式的 --input 一起使用");
    }
    const bool input_is_dir = std::filesystem::is_directory(options.input, error_code);
    std::filesystem::path output_root;
    if (options.out_dir_explicit) {
        output_root = options.out_dir;
    } else if (!options.output.empty()) {
        output_root = options.output;
    }

    // 输出格式（对齐官方 infer/cli.py：--format 优先，否则按输出扩展名推断，再缺省 wav）。
    const auto explicit_format =
        options.format.empty() ? std::nullopt : rvc::io::parse_audio_format(options.format);
    const auto extension_of = [](rvc::io::AudioFormat format) {
        return std::string(".") + std::string(rvc::io::audio_format_name(format));
    };
    if (!input_is_dir) {
        if (output_root.empty()) {
            return std::unexpected("单文件转换需要 --output <out.wav> 或 --out-dir <dir>");
        }
        std::filesystem::path output = output_root;
        const bool output_is_dir = options.out_dir_explicit || !output_root.has_extension() ||
                                   std::filesystem::is_directory(output_root, error_code);
        rvc::io::AudioFormat format = explicit_format.value_or(rvc::io::AudioFormat::Wav);
        if (output_is_dir) {
            output = output_root / options.input.stem();
            output += extension_of(format);
        } else {
            auto ext = output.extension().string().substr(1);
            std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            const auto inferred = rvc::io::parse_audio_format(ext);
            if (!inferred) return std::unexpected("不支持的输出文件扩展名：" + ext);
            format = explicit_format.value_or(*inferred);
            output.replace_extension(extension_of(format));
        }
        return std::vector<ConvertJob>{{options.input, output, format}};
    }

    // —— 目录批处理 ——
    if (output_root.empty()) {
        return std::unexpected("目录批处理需要 --out-dir <dir> 或 --output <dir>");
    }
    if (std::filesystem::exists(output_root, error_code) &&
        !std::filesystem::is_directory(output_root, error_code)) {
        return std::unexpected("--output/--out-dir 已存在且不是目录：" + path_to_utf8(output_root));
    }
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> files;  // (file, relative_parent)
    if (options.recursive) {
        for (auto it = std::filesystem::recursive_directory_iterator(
                     options.input, std::filesystem::directory_options::skip_permission_denied, error_code);
             it != std::filesystem::recursive_directory_iterator(); it.increment(error_code)) {
            if (error_code) {
                break;
            }
            if (!it->is_regular_file(error_code)) {
                continue;
            }
            if (!is_supported_batch_input(it->path())) {
                continue;
            }
            const auto relative = std::filesystem::relative(it->path(), options.input, error_code);
            files.emplace_back(it->path(),
                               error_code ? std::filesystem::path{} : relative.parent_path());
        }
    } else {
        for (auto it = std::filesystem::directory_iterator(
                     options.input, std::filesystem::directory_options::skip_permission_denied, error_code);
             it != std::filesystem::directory_iterator(); it.increment(error_code)) {
            if (error_code) {
                break;
            }
            if (!it->is_regular_file(error_code)) {
                continue;
            }
            if (is_supported_batch_input(it->path())) {
                files.emplace_back(it->path(), std::filesystem::path{});
            }
        }
    }
    if (files.empty()) {
        return std::unexpected("目录里没有受支持的音频文件（wav/flac/mp3/m4a/aac/wma/mp4）：" +
                               path_to_utf8(options.input));
    }
    std::ranges::sort(files, [](const auto& lhs, const auto& rhs) {
        return lhs.first.generic_u8string() < rhs.first.generic_u8string();
    });

    // 源版按输入 stem 生成文件，递归模式保留相对目录。
    const rvc::io::AudioFormat batch_format =
        explicit_format.value_or(rvc::io::AudioFormat::Wav);
    const std::string batch_ext = extension_of(batch_format);
    std::vector<ConvertJob> jobs;
    jobs.reserve(files.size());
    for (const auto& [file, relative_parent] : files) {
        const auto name = rvc::core::utf8_path(path_to_utf8(file.stem()) + batch_ext);
        jobs.push_back(ConvertJob{file, output_root / relative_parent / name, batch_format});
    }
    return jobs;
}

int run_convert(const std::vector<std::string>& args) {
    ConvertOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= args.size()) {
                std::println(stderr, "[convert] {} 缺少参数值", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_convert_help("rvc_cli");
            return 0;
        }
        if (arg == "--model") {
            options.model = rvc::core::utf8_path(next("--model"));
        } else if (arg == "--index") {
            options.index = rvc::core::utf8_path(next("--index"));
        } else if (arg == "--index-root") {
            options.index_root = rvc::core::utf8_path(next("--index-root"));
            options.index_root_explicit = true;
        } else if (arg == "--fp16" || arg == "--half-precision") {
            const std::string text = next("--fp16");
            const auto parsed = rvc::core::parse_precision_mode(text);
            if (!parsed) {
                std::println(stderr, "[convert] 不支持的 --fp16 {}（可选 auto/on/off）", text);
                return 2;
            }
            options.precision = std::string(rvc::core::precision_mode_name(*parsed));
            options.half = *parsed == rvc::core::PrecisionMode::On;
        } else if (arg == "--input") {
            options.input = rvc::core::utf8_path(next("--input"));
        } else if (arg == "--output") {
            options.output = rvc::core::utf8_path(next("--output"));
        } else if (arg == "--hubert-dir") {
            options.hubert_dir = next("--hubert-dir");
        } else if (arg == "--rmvpe") {
            options.rmvpe_path = next("--rmvpe");
        } else if (arg == "--fcpe") {
            options.fcpe_path = next("--fcpe");
        } else if (arg == "--pitch") {
            options.pitch = std::stoll(next("--pitch"));
        } else if (arg == "--f0-method") {
            options.f0_method = next("--f0-method");
        } else if (arg == "--index-rate") {
            options.index_rate = std::stof(next("--index-rate"));
        } else if (arg == "--protect") {
            options.protect = std::stof(next("--protect"));
        } else if (arg == "--rms-mix" || arg == "--rms-mix-rate") {
            options.rms_mix = std::stof(next("--rms-mix"));
        } else if (arg == "--resample-sr") {
            options.resample_sr = std::stoi(next("--resample-sr"));
        } else if (arg == "--format") {
            const std::string text = next("--format");
            auto parsed = rvc::io::parse_audio_format(text);
            if (!parsed) {
                std::println(stderr, "[convert] 不支持的 --format {}（可选 wav/flac/mp3/m4a）", text);
                return 2;
            }
            options.format = std::string(rvc::io::audio_format_name(*parsed));
        } else if (arg == "--wav-bits") {
            const std::string text = next("--wav-bits");
            if (text == "16") {
                options.wav_bits = 16;
            } else if (text == "24") {
                options.wav_bits = 24;
            } else if (text == "32" || text == "32f" || text == "f32" || text == "float32") {
                options.wav_bits = 32;
            } else {
                std::println(stderr, "[convert] 不支持的 --wav-bits {}（16 / 24 / 32f）", text);
                return 2;
            }
            options.wav_bits_explicit = true;
        } else if (arg == "--bitrate") {
            options.bitrate_kbps = std::stoi(next("--bitrate"));
            if (options.bitrate_kbps < 32 || options.bitrate_kbps > 512) {
                std::println(stderr, "[convert] --bitrate 必须在 32-512 kbps 之间（收到 {}）",
                             options.bitrate_kbps);
                return 2;
            }
        } else if (arg == "--sid" || arg == "--speaker-id") {
            options.sid = std::stoll(next("--sid"));
            options.sid_explicit = true;
        } else if (arg == "--device") {
            options.device = next("--device");
        } else if (arg == "--onnx-dir") {
            options.onnx_dir = rvc::core::utf8_path(next("--onnx-dir"));
        } else if (arg == "--dml-ort-dll" || arg == "--ort-dll") {
            options.dml_ort_dll = rvc::core::utf8_path(next("--dml-ort-dll"));
        } else if (arg == "--on-fallback") {
            options.on_fallback = next("--on-fallback");
            if (options.on_fallback != "cpu" && options.on_fallback != "error") {
                std::println(stderr, "[convert] 不支持的 --on-fallback {}（可选 cpu / error）",
                             options.on_fallback);
                return 2;
            }
        } else if (arg == "--half") {
            // --half 是 --fp16 on 的旧别名（官方没有显式开关；保留强制 fp16 语义）。
            options.half = true;
            options.precision = "on";
        } else if (arg == "--list-speakers") {
            options.list_speakers = true;
        } else if (arg == "--seed") {
            options.seed = std::stoll(next("--seed"));
        } else if (arg == "--x-pad") {
            options.x_pad = std::stoll(next("--x-pad"));
        } else if (arg == "--x-query") {
            options.x_query = std::stoll(next("--x-query"));
        } else if (arg == "--x-center") {
            options.x_center = std::stoll(next("--x-center"));
        } else if (arg == "--x-max") {
            options.x_max = std::stoll(next("--x-max"));
        } else if (arg == "--recursive") {
            options.recursive = true;
        } else if (arg == "--overwrite") {
            options.overwrite = true;
        } else if (arg == "--out-dir") {
            options.out_dir = rvc::core::utf8_path(next("--out-dir"));
            options.out_dir_explicit = true;
        } else {
            std::println(stderr, "[convert] 未知参数：{}（convert --help 查看用法）", arg);
            return 2;
        }
    }
    // --list-speakers 只需要 --model；不要求 --input/--output/--index。
    if (!options.model.empty() && !options.model.has_parent_path() && !std::filesystem::is_regular_file(options.model)) {
        const char* configured = std::getenv("weight_root");
        const auto directory = configured && *configured ? rvc::core::utf8_path(configured)
            : rvc_root_from_hubert_dir(options.hubert_dir) / "assets" / "weights";
        const auto candidate = directory / options.model;
        if (std::filesystem::is_regular_file(candidate)) options.model = candidate;
    }
    if (options.list_speakers) {
        if (options.model.empty()) {
            std::println(stderr, "[convert] --list-speakers 需要 --model <file.pth>");
            return 2;
        }
        return run_list_speakers(options.model);
    }
    if (options.model.empty() || options.input.empty()) {
        std::println(stderr, "[convert] 必须提供 --model 与 --input");
        return 2;
    }
    if (options.output.empty() && !options.out_dir_explicit) {
        std::println(stderr, "[convert] 必须提供 --output <out.wav|目录> 或 --out-dir <目录>");
        return 2;
    }
    const auto precision_mode = rvc::core::parse_precision_mode(options.precision);
    if (!precision_mode.has_value()) {
        std::println(stderr, "[convert] 不支持的 --fp16 {}（可选 auto/on/off）", options.precision);
        return 2;
    }
    if (*precision_mode == rvc::core::PrecisionMode::On && options.device == "cpu") {
        std::println(stderr,
                     "[convert] CPU 不支持 fp16：--fp16 on / --half 必须配合 --device cuda（或 cuda:N）");
        return 2;
    }
    if (options.f0_method != "rmvpe" && options.f0_method != "pm" && options.f0_method != "fcpe") {
        std::println(stderr, "[convert] 未知 --f0-method \"{}\"：支持 rmvpe / pm / fcpe", options.f0_method);
        return 2;
    }
    // 参数范围校验（对齐官方 infer/cli.py:224-231：index_rate/rms_mix 0..1、protect 0..0.5、
    // resample_sr 为 0 或 >=16000）。
    if (!(options.index_rate >= 0.0F && options.index_rate <= 1.0F)) {
        std::println(stderr, "[convert] --index-rate 必须在 0..1 之间（收到 {}）", options.index_rate);
        return 2;
    }
    if (!(options.rms_mix >= 0.0F && options.rms_mix <= 1.0F)) {
        std::println(stderr, "[convert] --rms-mix 必须在 0..1 之间（收到 {}）", options.rms_mix);
        return 2;
    }
    if (!(options.protect >= 0.0F && options.protect <= 0.5F)) {
        std::println(stderr, "[convert] --protect 必须在 0..0.5 之间（收到 {}）", options.protect);
        return 2;
    }
    if (options.resample_sr != 0 && options.resample_sr < 16000) {
        std::println(stderr, "[convert] --resample-sr 必须是 0 或 >=16000（收到 {}）", options.resample_sr);
        return 2;
    }
    if (options.recursive) {
        std::error_code recursive_error;
        if (!std::filesystem::is_directory(options.input, recursive_error)) {
            std::println(stderr, "[convert] --recursive 只对目录形式的 --input 有效");
            return 2;
        }
    }

    const auto started = std::chrono::steady_clock::now();
    auto synth_ckpt = rvc::io::load_checkpoint(options.model);
    if (!synth_ckpt) {
        std::println(stderr, "[convert] 读取模型失败：{}", synth_ckpt.error());
        return 1;
    }
    std::expected<std::shared_ptr<rvc::models::Synthesizer>, std::string> synthesizer =
        rvc::models::Synthesizer::load(*synth_ckpt);
    if (!synthesizer) {
        std::println(stderr, "[convert] 初始化生成器失败：{}", synthesizer.error());
        return 1;
    }
    // —— 说话人 ID 校验（官方 infer/cli.py::select_speaker 语义）——
    //   声明了 speaker_info：未显式给 --sid 时默认取声明中最小的 ID，显式 ID 必须在声明集合；
    //   没有声明：要求 0 <= sid < n_spk（emb_g 行数）。
    const int64_t n_spk = (*synthesizer)->config().spk_embed_dim;
    const auto declared_speakers = rvc::io::parse_speaker_info(*synth_ckpt, n_spk);
    int64_t sid = options.sid;
    if (!declared_speakers.empty()) {
        if (!options.sid_explicit) {
            sid = declared_speakers.front().id;   // parse_speaker_info 已按 id 升序
        } else {
            const bool declared =
                std::ranges::any_of(declared_speakers, [sid](const rvc::io::SpeakerEntry& entry) {
                    return entry.id == sid;
                });
            if (!declared) {
                std::string available;
                for (const auto& entry : declared_speakers) {
                    if (!available.empty()) available += ", ";
                    available += std::to_string(entry.id);
                }
                std::println(stderr, "[convert] 说话人 ID {} 未被该模型声明，可用 ID：{}", sid, available);
                return 2;
            }
        }
    } else if (n_spk <= 0) {
        std::println(stderr, "[convert] 模型缺少说话人信息（emb_g.weight），无法校验 --sid");
        return 2;
    } else if (sid < 0 || sid >= n_spk) {
        std::println(stderr, "[convert] 说话人 ID {} 超出范围，该模型可用 ID：0..{}", sid, n_spk - 1);
        return 2;
    }

    // —— 索引解析（官方 infer/cli.py:138-157::resolve_index + infer/vc/utils.py:7-57）——
    //   index_rate == 0 → 官方 resolve_index 提前返回 ""，不使用索引（显式 --index 也忽略）；
    //   显式 --index   → 文件名含 trained 时换成 added（官方 .replace("trained","added")），再查存在；
    //   未给 --index   → 按模型名（experiment）+ 说话人 ID 自动匹配 added 索引；找不到 exit 2。
    std::filesystem::path resolved_index;
    if (options.index_rate > 0.0F) {
        if (!options.index.empty()) {
            resolved_index = rvc::index::resolve_added_index_path(options.index);
            if (!std::filesystem::is_regular_file(resolved_index)) {
                std::println(stderr,
                             "[convert] 索引不存在：{}（--index 需指向 added_*.index；trained 名会自动替换成 "
                             "added）",
                             path_to_utf8(resolved_index));
                return 2;
            }
            std::println("[convert] 索引：{}（显式）", path_to_utf8(resolved_index));
        } else {
            rvc::index::IndexMatchOptions match_options;
            if (options.index_root_explicit) {
                match_options.roots.push_back(options.index_root);
            } else {
                match_options.roots = rvc::index::default_index_roots(
                    rvc_root_from_hubert_dir(options.hubert_dir), options.model);
            }
            match_options.speaker_id = sid;
            const auto match = rvc::index::find_matching_index(path_to_utf8(options.model), match_options);
            if (match.path.empty()) {
                std::println(stderr,
                             "[convert] 未找到与模型 {}（experiment=\"{}\"）和说话人 {} 匹配的 added 索引；已搜索：",
                             path_to_utf8(options.model), match.experiment, sid);
                for (const auto& root : match_options.roots) {
                    std::println(stderr, "  - {}", path_to_utf8(root));
                }
                std::println(stderr, "[convert] 可用 --index 显式指定，或用 --index-rate 0 关闭检索");
                return 2;
            }
            resolved_index = match.path;
            std::string match_note;
            if (match.standard_match) match_note += "standard-match";
            if (match.exact_model_match) {
                match_note += match_note.empty() ? "exact-model-match" : "+exact-model-match";
            }
            if (match.index_speaker_id.has_value()) {
                match_note += (match_note.empty() ? "" : "，") +
                              std::string("spkid=") + std::to_string(*match.index_speaker_id);
            }
            std::println("[convert] 索引：自动匹配 → {}（experiment={}，{}）", path_to_utf8(resolved_index),
                         match.experiment, match_note);
        }
    } else if (!options.index.empty()) {
        std::println("[convert] 索引率 0：忽略 --index（官方 resolve_index 语义）");
    }
    const auto hubert_dir = rvc::core::utf8_path(options.hubert_dir);
    auto hubert_ckpt = rvc::io::load_checkpoint(hubert_dir / "pytorch_model.bin");
    if (!hubert_ckpt) {
        std::println(stderr, "[convert] 读取 HuBERT 失败：{}", hubert_ckpt.error());
        return 1;
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_ckpt, hubert_dir / "config.json");
    if (!hubert) {
        std::println(stderr, "[convert] 初始化 HuBERT 失败：{}", hubert.error());
        return 1;
    }
    const bool needs_f0 = (*synthesizer)->config().if_f0 != 0;
    std::unique_ptr<rvc::models::Rmvpe> rmvpe;
    if (needs_f0 && options.f0_method == "rmvpe") {
        auto rmvpe_ckpt = rvc::io::load_checkpoint(rvc::core::utf8_path(options.rmvpe_path));
        if (!rmvpe_ckpt) {
            std::println(stderr, "[convert] 读取 RMVPE 失败：{}", rmvpe_ckpt.error());
            return 1;
        }
        auto loaded_rmvpe = rvc::models::Rmvpe::load(*rmvpe_ckpt);
        if (!loaded_rmvpe) {
            std::println(stderr, "[convert] 初始化 RMVPE 失败：{}", loaded_rmvpe.error());
            return 1;
        }
        rmvpe = std::move(*loaded_rmvpe);
    }
    std::unique_ptr<rvc::models::Fcpe> fcpe;

    // —— 设备 / 精度决策：官方 configs/config.py:21-44::get_device_dtype_sm 的 C++ 等价 ——
    // 第三后端：--device dml[:N]（ONNX Runtime DirectML；三网络前向走 ORT，DSP/索引/后处理仍在 CPU）。
    // 官方 DML 分支固定 fp32（configs/config.py:89-128,271-278），因此 --fp16 on 在 DML 下非法。
    const bool auto_device = options.device == "auto";
    if (auto_device) {
        const auto cuda = rvc::core::select_cuda_inference_device();
        options.device = cuda ? std::format("cuda:{}", *cuda) : "dml";
        std::println("[convert] 自动设备：{}", options.device);
    }
    const auto dml_adapter = rvc::models::dml::parse_adapter(options.device);
    bool dml_mode = dml_adapter.has_value();
    torch::Device device(torch::kCPU);
    int device_index = 0;
    if (dml_mode) {
        if (*precision_mode == rvc::core::PrecisionMode::On) {
            std::println(stderr,
                         "[convert] DirectML 后端固定 fp32（官方 DML 口径）：--fp16 on / --half 不支持，"
                         "请用 --fp16 auto 或 --fp16 off");
            return 2;
        }
        std::println("[convert] 设备：DirectML（adapter {} {}）· ONNX Runtime DML EP · fp32",
                     *dml_adapter, rvc::models::dml::adapter_name(*dml_adapter));
    } else if (options.device != "cpu") {
        try {
            device = torch::Device(options.device);
        } catch (const std::exception& error) {
            std::println(stderr, "[convert] 无法解析 --device {}：{}（支持 cpu / cuda[:N] / dml[:N]）",
                         options.device, error.what());
            return 2;
        }
        if (!device.is_cuda()) {
            std::println(stderr,
                         "[convert] --device 只支持 cpu / cuda[:N] / dml[:N]（收到 {}）", options.device);
            return 2;
        }
        device_index = device.has_index() ? device.index() : 0;
        // 真实分配探测：CUDA 构建未启用 / 无驱动 / 显存不足时给出明确错误（与旧行为一致）。
        try {
            auto probe =
                torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            (void)probe;
        } catch (const std::exception& error) {
            std::println(stderr, "[convert] CUDA 设备不可用（{}）：{}", options.device, error.what());
            return 1;
        }
    }
    const auto decision = rvc::core::resolve_precision(*precision_mode, device.is_cuda(), device_index);
    const torch::ScalarType dtype = decision.use_fp16 ? torch::kHalf : torch::kFloat32;
    if (dml_mode) {
        std::println("[convert] 精度：--fp16 {} → DirectML 固定 fp32（官方 DML 口径）",
                     rvc::core::precision_mode_name(*precision_mode));
    } else {
        std::println("[convert] 精度：--fp16 {} → {}", rvc::core::precision_mode_name(*precision_mode),
                     decision.reason);
    }
    if (device.is_cuda()) {
        try {
            (*synthesizer)->to(device, dtype);
            (*hubert)->to(device, dtype);
            if (rmvpe) rmvpe->to(device, dtype);
        } catch (const std::exception& error) {
            std::println(stderr, "[convert] 迁移到 {} 失败（需要 CUDA 构建与可用 GPU）：{}", options.device,
                         error.what());
            return 1;
        }
        std::println("[convert] 推理设备：{} / {}", device.str(), decision.use_fp16 ? "fp16" : "fp32");
    } else if (dml_mode) {
        std::println("[convert] 推理设备：dml / fp32（torch 张量仍在 CPU；三网络前向走 ORT-DML）");
    } else {
        std::println("[convert] 推理设备：cpu / fp32");
    }

    // —— DML 资产/会话加载（失败时按 --on-fallback 决定：error=报错退出 / cpu=回退 torch CPU）——
    std::shared_ptr<rvc::models::dml::DmlBackend> dml_backend;
    if (dml_mode) {
        const auto dml_load_started = std::chrono::steady_clock::now();
        rvc::models::dml::DmlOptions dml_options;
        dml_options.onnx_dir = options.onnx_dir;
        dml_options.rvc_root = rvc_root_from_hubert_dir(options.hubert_dir);
        dml_options.model_path = options.model;
        dml_options.ort_dll = options.dml_ort_dll;
        dml_options.adapter_index = *dml_adapter;
        auto loaded_dml = rvc::models::dml::DmlBackend::load(dml_options, *synthesizer);
        if (!loaded_dml) {
            if (auto_device || options.on_fallback == "cpu") {
                std::println(stderr,
                             "[convert] DML 不可用，回退 torch CPU：\n{}",
                             loaded_dml.error());
                dml_mode = false;
            } else {
                std::println(stderr, "[convert] DirectML 后端不可用：\n{}", loaded_dml.error());
                std::println(stderr,
                             "[convert] 可加 --on-fallback cpu 回退 torch CPU，或 --device cpu 直接走 CPU");
                return 2;
            }
        } else {
            dml_backend = std::move(*loaded_dml);
            const auto& info = dml_backend->info();
            const double dml_load_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - dml_load_started)
                                           .count();
            std::println("[convert] DML：ORT {}（{}）· EP={} · onnx 根={} · 会话加载 {:.0f} ms",
                         info.ort_version, info.ort_dll_path, info.execution_provider,
                         path_to_utf8(info.onnx_root), dml_load_ms);
            std::println("[convert] DML net_g：{}（{} · sr {} · f0={} · spk {}）",
                         info.generated_net_g ? "从检查点生成编码器、流和声码器" : path_to_utf8(info.model_dir), info.signature.version,
                         info.signature.sample_rate, info.signature.f0, info.signature.n_spk);
            for (const auto& warning : info.warnings) {
                std::println(stderr, "[convert] DML 警告：{}", warning);
            }
            if (auto_device && info.execution_provider != "dml") {
                dml_backend.reset();
                dml_mode = false;
                std::println("[convert] 自动设备：使用原生 CPU fp32");
            }
        }
    }

    std::shared_ptr<const rvc::index::FaissIndex> index;
    if (!resolved_index.empty()) {
        auto loaded_index = rvc::index::FaissIndex::load(resolved_index);
        if (!loaded_index) {
            std::println(stderr, "[convert] 读取索引失败：{}", loaded_index.error());
            return 1;
        }
        index = std::move(*loaded_index);
        std::println("[convert] 索引加载：{}（d={} ntotal={} nlist={} nprobe={}）", path_to_utf8(resolved_index),
                     index->dimension(), index->count(), index->nlist(), index->nprobe());
    }

    rvc::pipeline::OfflineOptions pipeline_options;
    pipeline_options.device = device;
    pipeline_options.dtype = dtype;
    pipeline_options.index = index;
    pipeline_options.f0_up_key = options.pitch;
    pipeline_options.protect = options.protect;
    pipeline_options.rms_mix_rate = options.rms_mix;
    pipeline_options.index_rate = options.index_rate;
    pipeline_options.resample_sr = options.resample_sr;
    pipeline_options.sid = sid;
    pipeline_options.f0_method = options.f0_method;
    if (dml_mode && dml_backend) {
        pipeline_options.backend = rvc::pipeline::OfflineOptions::Backend::Dml;
        pipeline_options.dml = dml_backend;
        pipeline_options.onnx_dir = dml_backend->info().onnx_root;
        pipeline_options.ort_dll = options.dml_ort_dll;
    }
    std::println("[convert] f0 方法：{} · 索引率：{:.2f} · 精度：{}", needs_f0 ? options.f0_method : "none",
                 options.index_rate, decision.use_fp16 ? "fp16" : "fp32");
    rvc::pipeline::apply_device_chunk_profile(pipeline_options);
    if (options.x_pad > 0) pipeline_options.x_pad = options.x_pad;
    if (options.x_query > 0) pipeline_options.x_query = options.x_query;
    if (options.x_center > 0) pipeline_options.x_center = options.x_center;
    if (options.x_max > 0) pipeline_options.x_max = options.x_max;
    std::println("[convert] 切段参数：x_pad={} x_query={} x_center={} x_max={}",
                 pipeline_options.x_pad, pipeline_options.x_query,
                 pipeline_options.x_center, pipeline_options.x_max);

    // —— 批处理 / 单文件任务收集（官方 infer/cli.py::collect_jobs 语义）——
    auto jobs_result = collect_convert_jobs(options);
    if (!jobs_result) {
        std::println(stderr, "[convert] {}", jobs_result.error());
        return 2;
    }
    const std::vector<ConvertJob>& jobs = *jobs_result;
    for (const auto& job : jobs) {
        if (!std::filesystem::exists(job.output)) continue;
        if (!options.overwrite) {
            std::println(stderr, "[convert] 输出已存在，请指定 --overwrite：{}", path_to_utf8(job.output));
            return 2;
        }
        std::error_code identity_error;
        if (std::filesystem::equivalent(job.input, job.output, identity_error)) {
            std::println(stderr, "[convert] 输出路径指向输入音频：{}", path_to_utf8(job.input));
            return 2;
        }
    }
    if (options.wav_bits_explicit && !jobs.empty() &&
        jobs.front().format != rvc::io::AudioFormat::Wav) {
        std::println(stderr, "[convert] --wav-bits 只对 WAV 输出生效（当前输出格式：{}）",
                     rvc::io::audio_format_name(jobs.front().format));
        return 2;
    }
    if (!jobs.empty()) {
        const auto format = jobs.front().format;
        std::string detail;
        if (format == rvc::io::AudioFormat::Wav) {
            detail = std::format("{}（{}-bit{}）", rvc::io::audio_format_name(format),
                                 options.wav_bits,
                                 options.wav_bits == 32 ? " float" : "");
        } else if (format == rvc::io::AudioFormat::Flac) {
            detail = "flac（16-bit 无损）";
        } else {
            detail = std::format("{}（{} kbps）", rvc::io::audio_format_name(format),
                                 options.bitrate_kbps);
        }
        std::println("[convert] 输出格式：{}", detail);
    }
    const bool batch = std::filesystem::is_directory(options.input) || jobs.size() > 1;
    if (batch) {
        std::filesystem::path output_root = options.out_dir_explicit ? options.out_dir
                                                                     : options.output;
        std::println("[convert] 批处理：{} 个文件 → {}（recursive={} overwrite={}）", jobs.size(),
                     path_to_utf8(output_root), options.recursive ? "true" : "false",
                     options.overwrite ? "true" : "false");
    }

    // 可选固定随机种子（推理里 net_g 的 z 噪声/source 噪声走 torch RNG）：
    // fp16 vs fp32 的数值对比必须用同一 seed；批处理时**每个文件前重置种子**，
    // 保证批量结果与逐个单文件转换逐字节一致。
    if (options.seed >= 0) {
        std::println("[convert] torch 随机种子 = {}（批处理时每个文件前重置）", options.seed);
    }

    // CPU/CUDA 走原有 torch 路径（逐字节不变）；Dml 走 ORT-DML 三网络前向（其余复用同一套 host 代码）。
    std::unique_ptr<rvc::pipeline::OfflinePipeline> pipeline;
    if (needs_f0 && options.f0_method == "fcpe") {
        auto loaded = rvc::models::Fcpe::load(rvc::core::utf8_path(options.fcpe_path), dml_backend);
        if (!loaded) {
            std::println(stderr, "[convert] 初始化 FCPE 失败：{}", loaded.error());
            return 1;
        }
        fcpe = std::move(*loaded);
        std::println("[convert] FCPE 模型：{} · {}", options.fcpe_path, fcpe->uses_directml() ? "DirectML" : "Torch CPU");
    }
    if (dml_mode && dml_backend) {
        pipeline = std::make_unique<rvc::pipeline::OfflinePipeline>(
            dml_backend, (*synthesizer)->config(), pipeline_options, rmvpe.get(), fcpe.get());
    } else {
        pipeline = std::make_unique<rvc::pipeline::OfflinePipeline>(
            **hubert, **synthesizer, rmvpe.get(), pipeline_options, fcpe.get());
    }

    const double load_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started).count();
    int success_count = 0;
    int failed_count = 0;
    double total_infer_ms = 0.0;
    double last_infer_ms = 0.0;
    double last_duration = 0.0;
    std::vector<std::pair<std::string, std::string>> failures;
    // 进度汇总：文件数 >= 10 时每 ~N/10 个文件打一行（小目录直接看逐文件日志即可）。
    const int64_t progress_step =
        jobs.size() >= 10 ? std::max<int64_t>(1, static_cast<int64_t>(jobs.size()) / 10) : 0;

    for (size_t job_index = 0; job_index < jobs.size(); ++job_index) {
        const ConvertJob& job = jobs[job_index];
        const std::string input_name = path_to_utf8(job.input);
        const std::string output_name = path_to_utf8(job.output);
        const std::string prefix = batch ? std::format("({}/{}) ", job_index + 1, jobs.size())
                                         : std::string{};

        std::error_code directory_error;
        if (!job.output.parent_path().empty()) {
            std::filesystem::create_directories(job.output.parent_path(), directory_error);
        }
        try {
            // 批处理：每个文件前重置 RNG，使该文件的结果与单独跑完全一致。
            if (options.seed >= 0) {
                torch::manual_seed(static_cast<std::uint64_t>(options.seed));
            }
            // 多格式输入（审计 P1-2）：WAV 走原 load_wav（数值不变），非 WAV 走 Media Foundation。
            auto loaded = rvc::core::load_audio(job.input);
            if (!loaded) {
                throw std::runtime_error("读取输入失败：" + loaded.error());
            }
            if (loaded->sample_rate != 16000) {
                auto resampled = rvc::core::resample_inference_input(*loaded);
                if (!resampled) {
                    throw std::runtime_error("输入重采样失败：" + resampled.error());
                }
                loaded = std::move(resampled);
            }
            // 官方 vc_single（infer/vc/modules.py:243-245）：16k 后按峰值归一化，峰值 > 0.95 才衰减。
            const double peak_before = loaded->samples.abs().max().item<double>();
            loaded->samples = rvc::core::normalize_input_peak(loaded->samples, 0.95);
            if (peak_before > 0.95) {
                std::println("[convert] {}输入峰值 {:.4f} > 0.95，已按官方口径归一化", prefix,
                             peak_before);
            }

            const auto infer_started = std::chrono::steady_clock::now();
            auto converted = pipeline->process(loaded->samples);
            if (!converted) {
                throw std::runtime_error("推理失败：" + converted.error());
            }
            last_infer_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - infer_started)
                                .count();
            total_infer_ms += last_infer_ms;

            const int output_sr = (options.resample_sr >= 16000) ? options.resample_sr
                                                                 : pipeline->target_sample_rate();
            last_duration = static_cast<double>(converted->numel()) / output_sr;
            rvc::io::AudioWriteOptions write_options;
            write_options.format = job.format;
            write_options.wav_bits = options.wav_bits;
            write_options.bitrate_kbps = options.bitrate_kbps;
            if (auto saved = rvc::io::write_audio_file(job.output, *converted, output_sr,
                                                       write_options);
                !saved) {
                throw std::runtime_error("写输出失败：" + saved.error());
            }
            ++success_count;
            if (batch) {
                std::println("[convert] {}完成：{} → {}（{:.2f}s @ {} Hz）", prefix,
                             path_to_utf8(job.input.filename()), path_to_utf8(job.output), last_duration,
                             output_sr);
            } else {
                std::println("[convert] 完成：{}（{:.2f}s @ {} Hz）", output_name, last_duration, output_sr);
            }
        } catch (const std::exception& error) {
            ++failed_count;
            failures.emplace_back(input_name, error.what());
            std::println(stderr, "[convert] {}失败：{}：{}", prefix, input_name, error.what());
        }
        if (batch && progress_step > 0 &&
            (static_cast<int64_t>(job_index) + 1) % progress_step == 0 &&
            job_index + 1 < jobs.size()) {
            std::println("[convert] 进度 {}/{}：成功 {}，失败 {}", job_index + 1, jobs.size(),
                         success_count, failed_count);
        }
    }

    if (batch) {
        std::println("[convert] 汇总：共 {} 个文件，成功 {}，失败 {}", jobs.size(),
                     success_count, failed_count);
        for (const auto& [input, message] : failures) {
            std::println(stderr, "[convert]   失败：{}：{}", input, message);
        }
    } else {
        std::println("[convert] 模型加载 {:.0f} ms，推理 {:.0f} ms（RTF={:.3f}）", load_ms,
                     last_infer_ms, last_infer_ms / 1000.0 / std::max(last_duration, 1e-6));
    }
    return failed_count > 0 ? 1 : 0;
}

// ============================================================================
// merge / extract-small：官方 train/process_ckpt.py 的模型工具（C++ 等价）
// ============================================================================

/// 采样率参数：接受 48000 / 48k / 48K 三种写法。
std::optional<int64_t> parse_sample_rate(std::string text) {
    if (text.empty()) return std::nullopt;
    try {
        if (text.back() == 'k' || text.back() == 'K') {
            text.pop_back();
            return static_cast<int64_t>(std::stod(text) * 1000.0 + 0.5);
        }
        return static_cast<int64_t>(std::stoll(text));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<std::string> parse_version(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text == "v1" || text == "1") return std::string("v1");
    if (text == "v2" || text == "2") return std::string("v2");
    return std::nullopt;
}

/// 打印 savee 摘要（merge/extract 共用）。
void print_model_summary(const std::filesystem::path& path) {
    auto checkpoint = rvc::io::load_checkpoint(path);
    if (!checkpoint) {
        std::println(stderr, "[模型工具] 产物读取失败（Python torch.load 仍可能可读）：{}",
                     checkpoint.error());
        return;
    }
    size_t half_count = 0;
    size_t float_count = 0;
    size_t enc_q_count = 0;
    for (const auto& [name, tensor] : checkpoint->weight) {
        if (name.rfind("enc_q", 0) == 0) ++enc_q_count;
        if (tensor.scalar_type() == torch::kHalf) {
            ++half_count;
        } else if (tensor.scalar_type() == torch::kFloat32) {
            ++float_count;
        }
    }
    std::string config_head;
    for (size_t i = 0; i < std::min<size_t>(checkpoint->config.size(), 4); ++i) {
        if (i != 0) config_head += ", ";
        config_head += checkpoint->config[i].debug();
    }
    std::println("[模型工具] 产物：{}", path_to_utf8(path));
    std::println("[模型工具]   weight={} 张量（half={} fp32={} enc_q={}），config={} 项 [{}…]，"
                 "sr={} f0={} version={}",
                 checkpoint->weight.size(), half_count, float_count, enc_q_count,
                 checkpoint->config.size(), config_head,
                 checkpoint_sample_rate(*checkpoint),
                 checkpoint_integer(*checkpoint, "f0", -1),
                 checkpoint_string(*checkpoint, "version", "?"));
    if (const auto speakers = rvc::io::parse_speaker_info(*checkpoint,
                                                          rvc::io::speaker_count(*checkpoint));
        !speakers.empty()) {
        std::println("[模型工具]   speaker_info={} 项（首项 id={} name={}）", speakers.size(),
                     speakers.front().id, speakers.front().name);
    }
}

int run_merge(const std::vector<std::string>& args) {
    std::filesystem::path model_a;
    std::filesystem::path model_b;
    std::filesystem::path out_path;
    rvc::io::MergeOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= args.size()) {
                std::println(stderr, "[merge] {} 缺少参数值", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_merge_help("rvc_cli");
            return 0;
        }
        if (arg == "--model-a") {
            model_a = rvc::core::utf8_path(next("--model-a"));
        } else if (arg == "--model-b") {
            model_b = rvc::core::utf8_path(next("--model-b"));
        } else if (arg == "--out") {
            out_path = rvc::core::utf8_path(next("--out"));
        } else if (arg == "--alpha") {
            options.alpha = std::stod(next("--alpha"));
        } else if (arg == "--version") {
            const std::string text = next("--version");
            auto version = parse_version(text);
            if (!version) {
                std::println(stderr, "[merge] --version 只支持 v1/v2，收到 {}", text);
                return 2;
            }
            options.version = *version;
        } else if (arg == "--sr") {
            const std::string text = next("--sr");
            auto sr = parse_sample_rate(text);
            if (!sr) {
                std::println(stderr, "[merge] 无法解析 --sr {}", text);
                return 2;
            }
            options.sr = *sr;
        } else if (arg == "--f0") {
            const std::string text = next("--f0");
            if (text != "0" && text != "1") {
                std::println(stderr, "[merge] --f0 只支持 0/1，收到 {}", text);
                return 2;
            }
            options.f0 = text == "1" ? 1 : 0;
        } else if (arg == "--info") {
            options.info = next("--info");
        } else if (arg == "--force") {
            options.force = true;
        } else {
            std::println(stderr, "[merge] 未知参数：{}（merge --help 查看用法）", arg);
            return 2;
        }
    }
    if (model_a.empty() || model_b.empty() || out_path.empty()) {
        std::println(stderr, "[merge] 必须提供 --model-a / --model-b / --out");
        return 2;
    }
    auto merged = rvc::io::merge_models(model_a, model_b, out_path, options);
    if (!merged) {
        std::println(stderr, "[merge] 失败：{}", merged.error());
        return 1;
    }
    print_model_summary(out_path);
    std::println("[merge] 完成：alpha={} → {}", options.alpha, path_to_utf8(out_path));
    return 0;
}

int run_extract_small(const std::vector<std::string>& args) {
    std::filesystem::path model_path;
    std::filesystem::path out_path;
    rvc::io::ExtractOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= args.size()) {
                std::println(stderr, "[extract-small] {} 缺少参数值", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_extract_help("rvc_cli");
            return 0;
        }
        if (arg == "--model") {
            model_path = rvc::core::utf8_path(next("--model"));
        } else if (arg == "--out") {
            out_path = rvc::core::utf8_path(next("--out"));
        } else if (arg == "--version") {
            const std::string text = next("--version");
            auto version = parse_version(text);
            if (!version) {
                std::println(stderr, "[extract-small] --version 只支持 v1/v2，收到 {}", text);
                return 2;
            }
            options.version = *version;
        } else if (arg == "--sr") {
            const std::string text = next("--sr");
            auto sr = parse_sample_rate(text);
            if (!sr) {
                std::println(stderr, "[extract-small] 无法解析 --sr {}", text);
                return 2;
            }
            options.sr = *sr;
        } else if (arg == "--f0") {
            const std::string text = next("--f0");
            if (text != "0" && text != "1") {
                std::println(stderr, "[extract-small] --f0 只支持 0/1，收到 {}", text);
                return 2;
            }
            options.f0 = text == "1" ? 1 : 0;
        } else if (arg == "--info") {
            options.info = next("--info");
        } else if (arg == "--no-half") {
            options.half = false;
        } else if (arg == "--force") {
            options.force = true;
        } else {
            std::println(stderr, "[extract-small] 未知参数：{}（extract-small --help 查看用法）", arg);
            return 2;
        }
    }
    if (model_path.empty() || out_path.empty()) {
        std::println(stderr, "[extract-small] 必须提供 --model / --out");
        return 2;
    }
    auto extracted = rvc::io::extract_small_model(model_path, out_path, options);
    if (!extracted) {
        std::println(stderr, "[extract-small] 失败：{}", extracted.error());
        return 1;
    }
    print_model_summary(out_path);
    std::println("[extract-small] 完成：{} → {}", path_to_utf8(model_path), path_to_utf8(out_path));
    return 0;
}

bool read_unicode_args(std::vector<std::string>& args) {
#ifdef _WIN32
    int wide_count = 0;
    const auto free_args = [](wchar_t** argv) { LocalFree(argv); };
    std::unique_ptr<wchar_t*, decltype(free_args)> wide_args(
        CommandLineToArgvW(GetCommandLineW(), &wide_count), free_args);
    if (!wide_args) {
        std::println(stderr, "无法读取命令行");
        return false;
    }
    args.clear();
    for (int i = 0; i < wide_count; ++i) {
        args.push_back(path_to_utf8(std::filesystem::path(wide_args.get()[i])));
    }
#endif
    return true;
}

#ifdef RVC_CLI_WITH_TRAIN
/// 解析数值参数（from_chars）：非法/越界抛 std::invalid_argument（由调用方转 exit 2）。
template <class T>
T train_option_number(std::string_view key, std::string_view value, T minimum) {
    T number{};
    const auto* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(number) || number < minimum) {
        throw std::invalid_argument(std::format("无效的参数：{} {}", key, value));
    }
    return number;
}

int run_prepare_dataset(std::vector<std::string> args, rvc::train::DatasetStage stage) try {
    if (!read_unicode_args(args)) return 2;
    using Stage = rvc::train::DatasetStage;
    const bool accepts_input = stage == Stage::All || stage == Stage::Preprocess;
    const bool accepts_models = stage == Stage::All || stage == Stage::Pitch || stage == Stage::Hubert;
    rvc::train::DatasetOptions options;
    options.official_slicer = true;
    options.official_per_seconds = 3.0;
    options.official_tail_seconds = options.official_per_seconds + options.official_overlap_seconds;
    std::filesystem::path root;
    std::string config_template;
    for (size_t i = 2; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "--help" || key == "-h") {
            print_help(args[0]);
            return 0;
        }
        if (key == "--overwrite") {
            options.overwrite = true;
            continue;
        }
        // 无值开关：--recursive（--input-dir 递归，C++ 便利超集）；--official-layout（assemble 写官方布局）。
        if (key == "--recursive") {
            options.input_dir_recursive = true;
            continue;
        }
        if (key == "--official-layout") {
            if (stage != Stage::Assemble) {
                std::println(stderr, "{} 只支持 assemble-dataset", key);
                return 2;
            }
            options.emit_official_layout = true;
            continue;
        }
        if (i + 1 == args.size()) {
            std::println(stderr, "{} 缺少参数值", key);
            return 2;
        }
        const auto& value = args[++i];
        if (key == "--rvc-root" && (accepts_models || stage == Stage::Assemble)) {
            root = rvc::core::utf8_path(value);
        }
        else if (key == "--out-dir") options.dataset_dir = value;
        else if (key == "--mute-dir" && (stage == Stage::All || stage == Stage::Assemble)) options.mute_dir = value;
        else if (key == "--input" && accepts_input) options.wavs.push_back(value);
        else if (key == "--input-dir" && accepts_input) options.input_dir = value;
        else if (key == "--speaker-id" && accepts_input)
            options.single_speaker_id = train_option_number<int>(key, value, 0);
        else if (key == "--speaker-root" && accepts_input) options.speaker_root = value;
        else if (key == "--speaker-manifest" && accepts_input) options.speaker_manifest = value;
        else if (key == "--config-template" && stage == Stage::Assemble) config_template = value;
        else if (key == "--n-process") {
            options.n_process = train_option_number<int>(key, value, 0);
        }
        else if (key == "--sample-rate" && accepts_input && (value == "32000" || value == "40000" || value == "48000")) {
            options.sample_rate = std::stoi(value);
        } else if (key == "--version" && accepts_input && (value == "v1" || value == "v2")) {
            options.version = value;
        } else if (key == "--device" && accepts_models) {
            if (const auto adapter = rvc::models::dml::parse_adapter(value)) {
                options.directml_adapter = *adapter;
                options.device = torch::kCPU;
            } else if (value == "cpu" || value == "cuda" || value.starts_with("cuda:")) {
                options.directml_adapter = -1;
                options.device = torch::Device(value);
            } else {
                throw std::invalid_argument("--device 需为 cpu、cuda[:N] 或 dml[:N]");
            }
        } else if (key == "--feature-devices" && accepts_models) {
            if (value.empty()) throw std::invalid_argument("--feature-devices 需要设备列表");
            options.feature_devices = value;
        } else if (key == "--pitch-devices" && (stage == Stage::Pitch || stage == Stage::All)) {
            if (value.empty()) throw std::invalid_argument("--pitch-devices 需要设备列表");
            options.pitch_devices = value;
        } else if (key == "--onnx-dir" && accepts_models) {
            options.directml_onnx_dir = value;
        } else if (key == "--f0-method" && accepts_input && (value == "rmvpe" || value == "pm" || value == "none")) {
            options.if_f0 = value != "none";
            if (options.if_f0) options.f0_method = value;
        } else {
            std::println(stderr, "无效的参数：{} {}", key, value);
            return 2;
        }
    }
    if (options.dataset_dir.empty() || ((stage == Stage::All || stage == Stage::Hubert) && root.empty())) {
        std::println(stderr, "需要 --out-dir；prepare-dataset 和 extract-features 还需要 --rvc-root");
        return 2;
    }
    const int input_modes = static_cast<int>(!options.wavs.empty()) +
                            static_cast<int>(!options.speaker_root.empty()) +
                            static_cast<int>(!options.speaker_manifest.empty()) +
                            static_cast<int>(!options.input_dir.empty());
    if (accepts_input && input_modes != 1) {
        std::println(stderr, "需要选择一种输入（--input、--input-dir、--speaker-root 或 --speaker-manifest）");
        return 2;
    }
    if (!root.empty()) {
        options.hubert_weights = path_to_utf8(root / "assets/hubert_base/pytorch_model.bin");
        if (options.mute_dir.empty() && std::filesystem::is_directory(root / "logs/mute"))
            options.mute_dir = path_to_utf8(root / "logs/mute");
        options.hubert_config = path_to_utf8(root / "assets/hubert_base/config.json");
        options.rmvpe_weights = path_to_utf8(root / "assets/rmvpe/rmvpe.pt");
    }
    // 官方 config.json 模板（<rvc_root>/configs/<v1|v2>/<32k|40k|48k>.json）：
    // assemble 的实际采样率/版本来自预处理阶段已发布的设置，CLI 侧不一定知道，因此只有显式
    // --config-template 才写 config.json；未给时仍写 filelist.txt 与各特征目录（官方 train.py 缺 config）。
    options.official_config_template = config_template;
    const auto result = rvc::train::run_dataset_stage(options, stage, [](int level, const std::string& message) {
        if (level < 3) std::println("{}", message);
    });
    if (!result) {
        std::println(stderr, "构建数据集失败：{}", result.error());
        return 1;
    }
    std::println("{} 完成（{} 段，{:.2f} 秒），清单：{}",
                 args[1], result->segments, result->seconds, result->manifest_path);
    if (!result->official_layout_dir.empty()) {
        std::println("官方布局目录：{}", result->official_layout_dir);
        std::println("官方 filelist：{}", result->official_filelist_path);
    }
    return 0;
} catch (const std::invalid_argument& error) {
    std::println(stderr, "数据集参数无效：{}", error.what());
    return 2;
} catch (const std::exception& error) {
    std::println(stderr, "构建数据集失败：{}", error.what());
    return 1;
}

int run_train_model(std::vector<std::string> args) try {
    if (!read_unicode_args(args)) return 2;
    rvc::train::TrainOptions options;
    for (std::size_t i = 2; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "--help" || key == "-h") {
            print_help(args[0]);
            return 0;
        }
        if (key == "--latest") options.if_latest = true;
        else if (key == "--save-weights") options.save_every_weights = true;
        // AMP 三态（官方 train.py:45-46 默认按 GPU 规则自动）：--amp 强制开 / --no-amp 强制关。
        else if (key == "--amp") options.amp_mode = rvc::train::TrainAmpMode::On;
        else if (key == "--no-amp") options.amp_mode = rvc::train::TrainAmpMode::Off;
        else if (key == "--cache-on-device") options.cache_data_on_device = true;
        else if (key == "--no-gan") options.use_gan = false;
        else {
            if (i + 1 == args.size()) throw std::invalid_argument(key + " 缺少参数值");
            const auto& value = args[++i];
            if (key == "--manifest") options.manifest_path = value;
            else if (key == "--filelist") options.filelist_path = value;
            else if (key == "--base-model") options.base_model = value;
            else if (key == "--discriminator-base") options.discriminator_base = value;
            else if (key == "--output") options.output_model = value;
            else if (key == "--checkpoint-dir") options.checkpoint_dir = value;
            else if (key == "--tensorboard-dir") options.tensorboard_dir = value;
            else if (key == "--log-interval") options.log_interval = train_option_number<int>(key, value, 0);
            else if (key == "--epochs") options.epochs = train_option_number<int>(key, value, 1);
            else if (key == "--batch-size") options.batch_size = train_option_number<int>(key, value, 1);
            else if (key == "--save-every") options.save_every_epoch = options.save_every = train_option_number<int>(key, value, 1);
            else if (key == "--max-segments") options.max_segments = train_option_number<int>(key, value, 0);
            else if (key == "--seed") options.seed = train_option_number<int64_t>(key, value, 0);
            else if (key == "--learning-rate") options.learning_rate = train_option_number<double>(key, value, std::numeric_limits<double>::min());
            else if (key == "--devices") options.devices = rvc::train::parse_training_devices(value);
            else if (key == "--amp-init-scale") options.amp_init_scale = train_option_number<float>(key, value, 1.0F);
            else if (key == "--device" && (value == "cpu" || value == "cuda" || value.starts_with("cuda:"))) {
                options.device = torch::Device(value);
            } else if (key == "--resume" && value == "auto") options.resume = rvc::train::TrainResumeMode::Auto;
            else if (key == "--resume" && value == "on") options.resume = rvc::train::TrainResumeMode::On;
            else if (key == "--resume" && value == "off") options.resume = rvc::train::TrainResumeMode::Off;
            else throw std::invalid_argument(std::format("无效的参数：{} {}", key, value));
        }
    }
    if (options.manifest_path.empty() && options.filelist_path.empty()) {
        throw std::invalid_argument("需要 --manifest <manifest.json> 或 --filelist <filelist.txt>（二选一）");
    }
    if (!options.manifest_path.empty() && !options.filelist_path.empty()) {
        throw std::invalid_argument("--manifest 与 --filelist 只能给一个（filelist 为官方训练格式）");
    }
    if (options.base_model.empty() || options.output_model.empty()) {
        throw std::invalid_argument("需要 --base-model 和 --output");
    }
    const auto base = rvc::core::utf8_path(options.base_model);
    const auto output = rvc::core::utf8_path(options.output_model);
    if (std::filesystem::exists(output) && std::filesystem::equivalent(base, output)) {
        throw std::invalid_argument("输出文件与底模指向同一文件");
    }
    std::optional<rvc::train::DatasetSummary> prepared;
    if (!options.manifest_path.empty()) {
        // 多说话人：n_spk 保持 0（Auto）——单说话人保持底模 emb_g 行数，多说话人官方固定 110 行
        // （webui.py:1291-1296）；speakers 传给 trainer 做 savee speaker_info 校验/导出。
        auto checked = rvc::train::validate_prepared_dataset(options.manifest_path);
        if (!checked) throw std::runtime_error(checked.error());
        prepared.emplace(std::move(*checked));
        for (const auto& speaker : prepared->speakers) {
            if (speaker.id < 0 || speaker.id >= std::numeric_limits<int>::max()) {
                throw std::runtime_error("清单中的说话人 ID 超出范围");
            }
            options.speakers.emplace_back(speaker.id, speaker.name);
        }
    }
    // --filelist：说话人从 filelist 第 6 字段（多说话人 speaker_name）由 trainer 读取。
    if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path());
    const auto result = rvc::train::train(options, {}, [](int level, const std::string& message) {
        if (level < 3) std::println("{}", message);
    });
    if (!result) throw std::runtime_error(result.error());
    if (!std::filesystem::is_regular_file(output)) {
        throw std::runtime_error("训练结束时输出模型文件不存在，请检查目标总轮数和输出路径");
    }
    std::println("已训练模型：{}（{} 轮，{} 步，续训起点 {}）", result->out_path,
                 result->epochs_done, result->steps_done, result->resumed_from_epoch);
    return 0;
} catch (const std::invalid_argument& error) {
    std::println(stderr, "训练参数无效：{}", error.what());
    return 2;
} catch (const std::exception& error) {
    std::println(stderr, "模型训练失败：{}", error.what());
    return 1;
}

int run_train_index(std::vector<std::string> args) try {
    if (!read_unicode_args(args)) return 2;
    std::string manifest;
    std::string feature_dir;        // 官方 3_feature*.npy 目录（train_index.py:105-119）
    std::string speaker_manifest;   // 多说话人清单（可选，逐说话人 _spkid 分组）
    std::string explicit_version;   // --version：覆盖按特征维度推断的 v1/v2
    const char* outside_env = std::getenv("RVC_OUTSIDE_INDEX_ROOT");
    if (!outside_env || !*outside_env) outside_env = std::getenv("outside_index_root");
    auto outside = rvc::core::utf8_path(outside_env && *outside_env ? outside_env : "assets/indices");
    std::string name;
    std::filesystem::path directory;
    for (std::size_t i = 2; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "--help" || key == "-h") {
            print_help(args[0]);
            return 0;
        }
        if (i + 1 == args.size()) throw std::invalid_argument(key + " 缺少参数值");
        const auto& value = args[++i];
        if (key == "--manifest") manifest = value;
        else if (key == "--feature-dir") feature_dir = value;
        else if (key == "--speaker-manifest") speaker_manifest = value;
        else if (key == "--outside-index-root") outside = rvc::core::utf8_path(value);
        else if (key == "--version") {
            if (value != "v1" && value != "v2") throw std::invalid_argument("--version 只支持 v1/v2");
            explicit_version = value;
        }
        else if (key == "--out-dir") directory = rvc::core::utf8_path(value);
        else if (key == "--name") name = value;
        else throw std::invalid_argument("未知参数：" + key);
    }
    if (directory.empty() || name.empty() || name.find_first_of("/\\:*?\"<>|") != std::string::npos) {
        throw std::invalid_argument("需要 --out-dir 和有效的 --name");
    }
    if (manifest.empty() == feature_dir.empty()) {
        throw std::invalid_argument("需要 --manifest <manifest.json> 或 --feature-dir <3_feature*.npy 目录>（二选一）");
    }
    std::vector<rvc::train::IndexFeatureGroup> groups;
    auto feature_time = std::filesystem::file_time_type::min();
    if (!feature_dir.empty()) {
        // 官方 train/train_index.py:105-119：直接读 3_feature*.npy 目录，按说话人分组。
        auto loaded = rvc::train::load_official_feature_groups(feature_dir, speaker_manifest);
        if (!loaded) throw std::runtime_error(loaded.error());
        groups = std::move(*loaded);
        std::println("特征目录：{}（{} 个说话人组）", feature_dir, groups.size());
    } else {
        const auto prepared = rvc::train::validate_prepared_dataset(manifest);
        if (!prepared) throw std::runtime_error(prepared.error());
        const auto count = static_cast<std::size_t>(prepared->segments);
        feature_time = std::filesystem::last_write_time(rvc::core::utf8_path(manifest));
        std::vector<torch::Tensor> features;
        std::vector<int64_t> speaker_ids;
        features.reserve(count);
        speaker_ids.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            auto sample = rvc::train::load_sample(manifest, i);
            if (!sample) throw std::runtime_error(sample.error());
            if (sample->training_repeat) continue;
            features.push_back(sample->hubert);
            speaker_ids.push_back(sample->speaker_id);
        }
        groups = rvc::train::group_index_features(features, speaker_ids, !prepared->speakers.empty());
    }
    std::filesystem::create_directories(directory);
    for (const auto& group : groups) {
        auto all_rows = rvc::index::prepare_experiment_features(group.features, directory, group.speaker_id);
        if (!all_rows) throw std::runtime_error(all_rows.error());
        auto vectors = std::move(*all_rows);
        const rvc::index::PreclusterOptions precluster;
        if (vectors.size(0) > precluster.threshold) {
            auto cluster = rvc::index::precluster_features(vectors, precluster);
            if (!cluster) throw std::runtime_error(cluster.error());
            vectors = std::move(cluster->features);
        }
        const auto rows = vectors.size(0);
        rvc::index::IvfBuildOptions options;
        options.nlist = static_cast<int>(std::max<int64_t>(
            1, std::min(static_cast<int64_t>(16 * std::sqrt(static_cast<double>(rows))), rows / 39)));
        // version：--version 优先，否则按特征维度推断（256→v1 / 768→v2，官方 train_index.py 同口径）。
        const std::string version =
            explicit_version.empty() ? (vectors.size(1) == 256 ? std::string("v1") : std::string("v2"))
                                     : explicit_version;
        const auto make_path = [&](bool trained) {
            return directory / rvc::core::utf8_path(rvc::index::make_ivf_index_name(
                {trained, options.nlist, options.nprobe, name, version, group.speaker_id}));
        };
        const auto trained = make_path(true);
        const auto added = make_path(false);
        const auto reusable = [feature_time](const std::filesystem::path& path) {
            std::error_code error;
            const auto time = std::filesystem::last_write_time(path, error);
            return !error && time >= feature_time;
        };
        if (reusable(added)) {
            std::println("复用索引：{}", path_to_utf8(added));
        } else {
            auto centroids = reusable(trained)
                ? rvc::index::load_trained_centroids(trained)
                : rvc::index::train_ivf(vectors, options, trained);
            if (!centroids) throw std::runtime_error(centroids.error());
            const auto result = rvc::index::build_ivf_index_from_centroids(vectors, *centroids, added, options);
            if (!result) throw std::runtime_error(result.error());
            std::println("已生成索引：{}（{} 向量）", path_to_utf8(added), rows);
        }
        auto linked = rvc::index::link_external_index(added, outside, rvc::core::utf8_path(name));
        if (!linked) std::println(stderr, "外部索引链接失败：{}", linked.error());
    }
    return 0;
} catch (const std::invalid_argument& error) {
    std::println(stderr, "索引参数无效：{}", error.what());
    return 2;
} catch (const std::exception& error) {
    std::println(stderr, "构建索引失败：{}", error.what());
    return 1;
}
#endif

int run_model_info(std::vector<std::string> args) {
    if (!read_unicode_args(args)) return 2;
    const bool change = args[1] == "change-info";
    std::filesystem::path model;
    std::filesystem::path output;
    std::filesystem::path root = ".", name;
    std::optional<std::string> info;
    bool force = false;
    for (size_t i = 2; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--help" || arg == "-h") {
            print_model_info_help(args[0], change);
            return 0;
        }
        if (change && arg == "--force") {
            force = true;
            continue;
        }
        if (i + 1 == args.size()) {
            std::println(stderr, "{} 缺少参数值", arg);
            return 2;
        }
        if (arg == "--model") {
            model = rvc::core::utf8_path(args[++i]);
        } else if (change && arg == "--out") {
            output = rvc::core::utf8_path(args[++i]);
        } else if (change && arg == "--name") {
            name = rvc::core::utf8_path(args[++i]);
            if (name.has_parent_path() || name == "." || name == "..")
                throw std::invalid_argument("--name 需要文件名");
        } else if (change && arg == "--rvc-root") {
            root = rvc::core::utf8_path(args[++i]);
        } else if (change && arg == "--info") {
            info = args[++i];
        } else {
            std::println(stderr, "未知参数：{}", arg);
            return 2;
        }
    }
    if (model.empty() || (change && !info)) {
        std::println(stderr, "缺少 --model 或 change-info 所需的 --info");
        return 2;
    }
    if (change) {
        if (!name.empty() && !output.empty()) throw std::invalid_argument("--name 与 --out 只能选一个");
        if (output.empty()) {
            output = root / "assets/weights" / (name.empty() ? model.filename() : name);
            force = true;
        }
        auto result = rvc::io::change_model_info(model, output, std::move(*info), force);
        if (!result) {
            std::println(stderr, "修改模型信息失败：{}", result.error());
            return 1;
        }
        std::println("已保存模型：{}", path_to_utf8(output));
    } else {
        auto result = rvc::io::show_model_info(model);
        if (!result) {
            std::println(stderr, "读取模型信息失败：{}", result.error());
            return 1;
        }
        std::println("{}", *result);
    }
    return 0;
}


// ============================================================================
// dml-probe：DirectML 第三后端的模块级数值自检（torch CPU 参考 vs ORT-DML 会话）
//
// 这是 rvc_test_dml 的等价能力，但不新增 490MB 测试 exe：直接放在 rvc_cli 里，用户/验收
// 可以用同一条命令行复核「导出图是否与 C++ 主机实现一致」。验收阈值参考 wave1_dml-proto.md
// §8.5：hubert ≤5e-5 且 SNR≥100 dB；rmvpe ≤5e-6 且 ≥110 dB；net_g ≤1e-3 且 ≥70 dB。
// ============================================================================

struct TensorCompare {
    double max_abs = 0.0;
    double snr_db = 0.0;
};

TensorCompare compare_tensors(const torch::Tensor& reference, const torch::Tensor& candidate) {
    torch::Tensor ref = reference.detach().to(torch::kCPU).to(torch::kFloat32).contiguous().flatten();
    torch::Tensor out = candidate.detach().to(torch::kCPU).to(torch::kFloat32).contiguous().flatten();
    if (ref.numel() != out.numel()) {
        throw std::runtime_error(std::format("dml-probe：形状不一致（{} vs {}）", ref.numel(),
                                             out.numel()));
    }
    const torch::Tensor diff = ref - out;
    const double noise = (diff * diff).sum().item<double>();
    const double signal = (ref * ref).sum().item<double>();
    TensorCompare result;
    result.max_abs = diff.abs().max().item<double>();
    result.snr_db = noise == 0.0 ? std::numeric_limits<double>::infinity()
                                 : 10.0 * std::log10(signal / noise);
    return result;
}

struct ProbeCheck {
    std::string name;
    TensorCompare compare;
    bool pass = false;
};

void print_probe_check(const ProbeCheck& check, double max_abs_limit, double snr_limit,
                       std::string_view extra = {}) {
    std::println("[dml-probe] {:<10} max_abs={:.3e}（限 {:.0e}） SNR={:.2f} dB（限 {:.0f}） {} {}",
                 check.name, check.compare.max_abs, max_abs_limit, check.compare.snr_db, snr_limit,
                 check.pass ? "PASS" : "FAIL", extra);
}

int run_dml_probe(const std::vector<std::string>& args) {
    std::filesystem::path model;
    std::filesystem::path input;
    std::string hubert_dir = "assets/hubert_base";
    std::string rmvpe_path = "assets/rmvpe/rmvpe.pt";
    std::filesystem::path onnx_dir;
    std::filesystem::path ort_dll;
    int adapter = 0;
    int64_t seed = 42;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= args.size()) {
                std::println(stderr, "[dml-probe] {} 缺少参数值", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (arg == "--help" || arg == "-h") {
            std::println("用法：rvc_cli dml-probe --model <pth> --input <音频> [选项]");
            std::println("      模块级数值自检：LibTorch CPU 参考 vs ONNX Runtime DML 会话（HuBERT/RMVPE/net_g）。");
            std::println("  --model <pth>       必填：推理模型（从原始权重生成网络，或使用配套图）");
            std::println("  --input <音频>      必填：16 kHz 附近的人声（内部重采样到 16 kHz + 峰值归一化）");
            std::println("  --hubert-dir <dir>  HuBERT 目录，默认 assets/hubert_base（同时推导 RVC 包根）");
            std::println("  --rmvpe <file>      RMVPE 权重，默认 assets/rmvpe/rmvpe.pt");
            std::println("  --onnx-dir <dir>    ONNX 资产根（默认 <RVC包>/assets/onnx）");
            std::println("  --dml-ort-dll <dll> onnxruntime.dll（默认自动搜索；也可 env RVC_DML_ORT_DLL）");
            std::println("  --device dml[:N]    选择 DirectML 适配器，默认 dml:0");
            std::println("  --seed <int>        噪声种子，默认 42（保证可复现）");
            std::println("  --help, -h          显示本帮助");
            return 0;
        }
        if (arg == "--model") {
            model = rvc::core::utf8_path(next("--model"));
        } else if (arg == "--input") {
            input = rvc::core::utf8_path(next("--input"));
        } else if (arg == "--hubert-dir") {
            hubert_dir = next("--hubert-dir");
        } else if (arg == "--rmvpe") {
            rmvpe_path = next("--rmvpe");
        } else if (arg == "--onnx-dir") {
            onnx_dir = rvc::core::utf8_path(next("--onnx-dir"));
        } else if (arg == "--dml-ort-dll" || arg == "--ort-dll") {
            ort_dll = rvc::core::utf8_path(next("--dml-ort-dll"));
        } else if (arg == "--device") {
            auto selected = rvc::models::dml::parse_adapter(next("--device"));
            if (!selected) {
                std::println(stderr, "[dml-probe] --device 需要 dml 或 dml:N");
                return 2;
            }
            adapter = *selected;
        } else if (arg == "--seed") {
            seed = std::stoll(next("--seed"));
        } else {
            std::println(stderr, "[dml-probe] 未知参数：{}（dml-probe --help 查看用法）", arg);
            return 2;
        }
    }
    if (model.empty() || input.empty()) {
        std::println(stderr, "[dml-probe] 必须提供 --model 与 --input（dml-probe --help 查看用法）");
        return 2;
    }

    const auto started = std::chrono::steady_clock::now();
    auto checkpoint = rvc::io::load_checkpoint(model);
    if (!checkpoint) {
        std::println(stderr, "[dml-probe] 读取模型失败：{}", checkpoint.error());
        return 1;
    }
    std::expected<std::shared_ptr<rvc::models::Synthesizer>, std::string> synthesizer =
        rvc::models::Synthesizer::load(*checkpoint);
    if (!synthesizer) {
        std::println(stderr, "[dml-probe] 初始化生成器失败：{}", synthesizer.error());
        return 1;
    }
    const auto& config = (*synthesizer)->config();
    const std::filesystem::path hubert_path = rvc::core::utf8_path(hubert_dir);
    auto hubert_ckpt = rvc::io::load_checkpoint(hubert_path / "pytorch_model.bin");
    if (!hubert_ckpt) {
        std::println(stderr, "[dml-probe] 读取 HuBERT 失败：{}", hubert_ckpt.error());
        return 1;
    }
    auto hubert = rvc::models::HubertModel::load(*hubert_ckpt, hubert_path / "config.json");
    if (!hubert) {
        std::println(stderr, "[dml-probe] 初始化 HuBERT 失败：{}", hubert.error());
        return 1;
    }
    auto rmvpe_ckpt = rvc::io::load_checkpoint(rvc::core::utf8_path(rmvpe_path));
    if (!rmvpe_ckpt) {
        std::println(stderr, "[dml-probe] 读取 RMVPE 失败：{}", rmvpe_ckpt.error());
        return 1;
    }
    auto rmvpe = rvc::models::Rmvpe::load(*rmvpe_ckpt);
    if (!rmvpe) {
        std::println(stderr, "[dml-probe] 初始化 RMVPE 失败：{}", rmvpe.error());
        return 1;
    }
    auto audio = rvc::core::load_audio(input);
    if (!audio) {
        std::println(stderr, "[dml-probe] 读取输入失败：{}", audio.error());
        return 1;
    }
    if (audio->sample_rate != 16000) {
        auto resampled = rvc::core::resample_inference_input(*audio);
        if (!resampled) {
            std::println(stderr, "[dml-probe] 输入重采样失败：{}", resampled.error());
            return 1;
        }
        audio = std::move(resampled);
    }
    torch::Tensor audio_16k =
        rvc::core::normalize_input_peak(audio->samples, 0.95).to(torch::kCPU).to(torch::kFloat32);

    std::vector<std::string> warnings;
    rvc::models::dml::DmlOptions dml_options;
    dml_options.onnx_dir = onnx_dir;
    dml_options.rvc_root = rvc_root_from_hubert_dir(hubert_dir);
    dml_options.model_path = model;
    dml_options.ort_dll = ort_dll;
    dml_options.adapter_index = adapter;
    auto backend = rvc::models::dml::DmlBackend::load(dml_options, *synthesizer);
    if (!backend) {
        std::println(stderr, "[dml-probe] DirectML 后端不可用：\n{}", backend.error());
        return 1;
    }
    const auto& info = (*backend)->info();
    std::println("[dml-probe] 输入：{}（{:.2f} s @16 kHz，{} 采样）", path_to_utf8(input),
                 static_cast<double>(audio_16k.numel()) / 16000.0, audio_16k.numel());
    std::println("[dml-probe] DML：ORT {}（{}）· EP={} · onnx 根={}", info.ort_version,
                 info.ort_dll_path, info.execution_provider, path_to_utf8(info.onnx_root));
    for (const auto& warning : info.warnings) {
        std::println(stderr, "[dml-probe] DML 警告：{}", warning);
    }

    int failed = 0;
    auto record = [&failed](ProbeCheck check, double max_abs_limit, double snr_limit,
                            std::string_view extra = {}) {
        check.pass = check.compare.max_abs <= max_abs_limit && check.compare.snr_db >= snr_limit;
        if (!check.pass) {
            ++failed;
        }
        print_probe_check(check, max_abs_limit, snr_limit, extra);
    };

    try {
    // ---- 1) HuBERT v1/v2：torch CPU（C++ 实现）vs ORT-DML 图 ----
    torch::Tensor hubert_input = audio_16k.reshape({1, audio_16k.numel()});
    const bool version_v2 = config.version == "v2";
    const torch::Tensor torch_v1 = (*hubert)->extract(hubert_input, /*v1=*/true);
    const torch::Tensor torch_v2 = (*hubert)->extract(hubert_input, /*v1=*/false);
    const torch::Tensor dml_v1 = (*backend)->hubert_features(audio_16k, /*v1=*/true);
    const torch::Tensor dml_v2 = (*backend)->hubert_features(audio_16k, /*v1=*/false);
    record({"hubert.v1", compare_tensors(torch_v1, dml_v1)}, 5e-5, 100.0);
    record({"hubert.v2", compare_tensors(torch_v2, dml_v2)}, 5e-5, 100.0);
    record({"hubert.used", compare_tensors(version_v2 ? torch_v2 : torch_v1,
                                           version_v2 ? dml_v2 : dml_v1)},
           5e-5, 100.0);

    // ---- 2) RMVPE：mel 前端（C++ float64）+ 网络（torch C++ vs ORT-DML）+ decode ----
    const torch::Tensor mel = (*rmvpe)->extract_mel(audio_16k);
    const torch::Tensor torch_salience = (*rmvpe)->hidden(mel);
    const torch::Tensor dml_salience = (*backend)->rmvpe_salience(mel);
    record({"rmvpe", compare_tensors(torch_salience, dml_salience)}, 5e-6, 110.0);
    const auto torch_f0 = (*rmvpe)->decode(torch_salience);
    const auto dml_f0 = (*rmvpe)->decode(dml_salience);
    size_t f0_diff = 0;
    double f0_max_diff = 0.0;
    for (size_t i = 0; i < std::min(torch_f0.size(), dml_f0.size()); ++i) {
        const double diff = std::abs(static_cast<double>(torch_f0[i]) - dml_f0[i]);
        if (diff > 0.0) {
            ++f0_diff;
            f0_max_diff = std::max(f0_max_diff, diff);
        }
    }
    // f0 解码对 salience 的极小差异敏感：只要求 max|Δ| 可忽略（<0.01 Hz）；差异帧数仅作统计
    // （float32 舍入会让个别帧变化 <0.001 Hz，属于正常数值噪声）。
    const bool f0_pass = f0_max_diff <= 0.01;
    if (!f0_pass) {
        ++failed;
    }
    std::println("[dml-probe] rmvpe.f0  {} 帧中 {} 帧不同（max|Δ|={:.3f} Hz） {}",
                 std::min(torch_f0.size(), dml_f0.size()), f0_diff, f0_max_diff,
                 f0_pass ? "PASS" : "FAIL");

    // ---- 3) net_g：torch CPU 生成器 vs ORT-DML 图（固定噪声 + 固定输入） ----
    torch::manual_seed(static_cast<std::uint64_t>(seed));
    const bool if_f0 = config.if_f0 != 0;
    const bool use_v2 = version_v2;
    const torch::Tensor base_feats = use_v2 ? torch_v2 : torch_v1;
    torch::Tensor phone = torch::nn::functional::interpolate(
                              base_feats.permute({0, 2, 1}),
                              torch::nn::functional::InterpolateFuncOptions()
                                  .scale_factor(std::vector<double>{2.0})
                                  .mode(torch::kNearest))
                              .permute({0, 2, 1});
    const int64_t frames = phone.size(1);
    const torch::Tensor lengths = torch::tensor({frames}, torch::kInt64);
    const torch::Tensor pitch = torch::randint(1, 256, std::vector<int64_t>{1, frames},
                                               torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor pitchf = torch::rand({1, frames}, torch::kFloat32) * 1050.0 + 50.0;
    pitchf.slice(1, 0, std::min<int64_t>(4, frames)).fill_(0.0);
    const torch::Tensor sid = torch::tensor({0}, torch::kInt64);
    const torch::Tensor z_noise =
        torch::randn({1, config.inter_channels, frames},
                     torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    const torch::Tensor src_noise =
        torch::randn({1, frames * synthesizer_upsample_product(config), 1},
                     torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
    rvc::models::Synthesizer::InferOptions infer_options;
    infer_options.noise = z_noise;
    infer_options.source_noise = src_noise;
    const torch::Tensor torch_audio =
        if_f0 ? (*synthesizer)->infer(phone, lengths, pitch, pitchf, sid, infer_options)
              : (*synthesizer)->infer(phone, lengths, torch::Tensor(), torch::Tensor(), sid,
                                      infer_options);
    const torch::Tensor dml_audio =
        if_f0 ? (*backend)->synthesize(phone, lengths, pitch, pitchf, sid, z_noise, src_noise)
              : (*backend)->synthesize(phone, lengths, torch::Tensor(), torch::Tensor(), sid,
                                       z_noise, src_noise);
    // net_g 阈值：SNR ≥70 dB 是主指标；max_abs 限 2.5e-3 而不是 wave1 设计里的 1e-3 ——
    // 后者是「ORT-CPU vs Python torch」的阈值，这里对拍的是「ORT-DML vs C++ LibTorch」，
    // 已经包含 C++ 生成器自身与 Python 参考的差异（实测 1.60e-3 / 75.4 dB）。
    record({"net_g", compare_tensors(torch_audio, dml_audio)}, 2.5e-3, 70.0);
    } catch (const std::exception& error) {
        ++failed;
        std::println(stderr, "[dml-probe] 检查异常（FAIL）：{}", error.what());
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
    if (failed == 0) {
        std::println("[dml-probe] OK：全部检查通过（EP={}，总耗时 {:.0f} ms）", info.execution_provider,
                     total_ms);
        return 0;
    }
    std::println(stderr, "[dml-probe] FAILED：{} 项不达标（总耗时 {:.0f} ms）", failed, total_ms);
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    init_console();
    std::vector<std::string> args(argv, argv + argc);
    if (args.size() == 1) {
        return run_smoke();
    }
    if (args[1] == "convert") {
        if (!read_unicode_args(args)) return 2;
        return run_convert(std::vector<std::string>(args.begin() + 2, args.end()));
    }
    if (args[1] == "dml-probe") {
        return run_dml_probe(std::vector<std::string>(args.begin() + 2, args.end()));
    }
    if (args[1] == "merge") {
        if (!read_unicode_args(args)) return 2;
        return run_merge(std::vector<std::string>(args.begin() + 2, args.end()));
    }
    if (args[1] == "separate") {
        if (!read_unicode_args(args)) return 2;
        return run_separate_cli(std::span<const std::string>(args).subspan(2));
    }
    if (args[1] == "pymss") {
        if (!read_unicode_args(args)) return 2;
        return run_pymss_cli(std::span<const std::string>(args).subspan(2));
    }
    if (args[1] == "extract-small" || args[1] == "extract_small") {
        if (!read_unicode_args(args)) return 2;
        return run_extract_small(std::vector<std::string>(args.begin() + 2, args.end()));
    }
    if (args[1] == "show-info" || args[1] == "change-info") {
        return run_model_info(std::move(args));
    }
    if (args[1] == "package-model") {
        if (!read_unicode_args(args)) return 2;
        return run_model_package(std::span<const std::string>(args).subspan(2));
    }
#ifdef RVC_CLI_WITH_TRAIN
    if (args[1] == "prepare-dataset") {
        return run_prepare_dataset(std::move(args), rvc::train::DatasetStage::All);
    }
    if (args[1] == "preprocess") {
        return run_prepare_dataset(std::move(args), rvc::train::DatasetStage::Preprocess);
    }
    if (args[1] == "extract-f0") {
        return run_prepare_dataset(std::move(args), rvc::train::DatasetStage::Pitch);
    }
    if (args[1] == "extract-features") {
        return run_prepare_dataset(std::move(args), rvc::train::DatasetStage::Hubert);
    }
    if (args[1] == "assemble-dataset") {
        return run_prepare_dataset(std::move(args), rvc::train::DatasetStage::Assemble);
    }
    if (args[1] == "train-model") {
        return run_train_model(args);
    }
    if (args[1] == "train-index") {
        return run_train_index(std::move(args));
    }
#endif
    // 顶层 --list-speakers：rvc_cli --list-speakers --model <file.pth>
    // （--model 位置任意；模型路径也可以直接跟在 --list-speakers 后面）
    if (std::ranges::find(args.begin() + 1, args.end(), std::string("--list-speakers")) != args.end()) {
        std::filesystem::path model_path;
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& arg = args[i];
            if (arg == "--list-speakers") {
                continue;
            }
            if (arg == "--model") {
                if (i + 1 >= args.size()) {
                    std::println(stderr, "--list-speakers：--model 缺少参数值");
                    return 2;
                }
                model_path = args[++i];
                continue;
            }
            if (arg == "--help" || arg == "-h") {
                print_help(args[0]);
                return 0;
            }
            if (model_path.empty() && !arg.empty() && arg[0] != '-') {
                model_path = arg;
                continue;
            }
            std::println(stderr, "未知参数：{}", arg);
            return 2;
        }
        if (model_path.empty()) {
            std::println(stderr, "用法：{} --list-speakers --model <file.pth>", args[0]);
            return 2;
        }
        return run_list_speakers(model_path);
    }
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--help" || args[i] == "-h") {
            print_help(args[0]);
            return 0;
        }
        if (args[i] == "--probe-formats") {
            const auto probe = rvc::io::probe_media_foundation_encoders();
            std::println("[probe-formats] Windows Media Foundation 编码器探测（0.05s 静音试写；"
                         "WAV 为纯 C++，不经 MF）：");
            for (const auto& entry : probe) {
                std::println("  {:<5} {:<6} {}", entry.format,
                             entry.available ? "可用" : "不可用", entry.detail);
            }
            if (std::ranges::none_of(probe, [](const auto& entry) { return entry.available; })) {
                std::println("[probe-formats] 结论：系统 MF 无可用 FLAC/MP3/M4A 写容器；"
                             "请用 --format wav + ffmpeg/PyAV 转码");
            }
            return 0;
        }
        if (args[i] == "--probe" && i + 1 < args.size()) {
            return probe(std::filesystem::path(args[++i]));
        }
        if (args[i] == "--ref" && i + 1 < args.size()) {
            return ref_dump(std::filesystem::path(args[++i]));
        }
        std::println(stderr, "未知参数：{}", args[i]);
        print_help(args[0]);
        return 2;
    }
    print_help(args[0]);
    return 2;
}
