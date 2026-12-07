# package_cpu.ps1 —— 打包 voc 基础发行目录（唯一 voc.exe；默认 dist\cpu，目录名为历史兼容）
#
# 用法：
#   cmake --preset cpu-release -S code
#   cmake --build --preset cpu-release
#   pwsh -File code\tools\package_cpu.ps1
#   pwsh -File code\tools\package_cpu.ps1 -Out D:\dist\voc-cpu
#
# 说明：
#   - 产品只有一个程序 voc.exe（/MT 静态 CRT，TVLIB_WITH_CUDA=OFF）：
#     无参数启动 GUI；带子命令（如 selftest / vocsp / gsv-asr / gsv-models）时以控制台 CLI 模式运行。
#     **启动不依赖任何 CUDA DLL**（cudnn/cublas/cufft/cusparse/cusolver/nvrtc 都不需要）。
#   - 仍然动态依赖两个 OpenMP 运行时：
#       libiomp5md.dll  Intel oneAPI（torch 内部用）
#       VCOMP140.DLL    MSVC OpenMP（torch_cpu 的 /openmp 部分）
#     所以连同 exe 一起拷进 dist，运行时无需改系统 PATH。
param(
    [string]$Root = "",
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"

if (-not $Root) { $Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path }
$Root = (Resolve-Path $Root).Path
if (-not $Out) { $Out = Join-Path $Root "dist\cpu" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$bin = Join-Path $Root "out\bin"
$cpuBin = Join-Path $Root "out\cpu\bin"
$gpuDeps = "  - cublas64_13.dll（CUDA Toolkit 13.3 的 bin\x64，需在 PATH 或与本模块同目录）
  - VCOMP140.DLL（VC++ 运行库，系统通常自带）
  - NVIDIA 驱动（nvcuda.dll）"
$exes = @("voc.exe")

$copied = @()
foreach ($name in $exes) {
    $src = Join-Path $cpuBin $name
    if (-not (Test-Path -LiteralPath $src)) { throw "缺少 $src（在 code 目录构建 cpu-release 预设）" }
    Copy-Item $src $Out -Force
    $copied += $name
}
Copy-Item (Join-Path $Root 'gsv_cpp/third_party/tojyutping/LICENSE') (Join-Path $Out 'LICENSE.ToJyutping.txt') -Force
Copy-Item (Join-Path $Root 'code/resources/gsv/LICENSE') (Join-Path $Out 'LICENSE.GPT-SoVITS.txt') -Force
foreach ($name in @('voc_ct2.dll', 'ctranslate2.dll', 'LICENSE.CTranslate2.txt')) {
    Copy-Item -LiteralPath (Join-Path $cpuBin $name) -Destination $Out -Force -ErrorAction Stop
}
$funasr = Join-Path $bin 'funasr'
foreach ($name in @('llama-funasr-cli.exe', 'llama-funasr-paraformer.exe', 'punc/sherpa-onnx-c-api.dll', 'punc/onnxruntime.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $funasr $name) -PathType Leaf)) { throw "缺少 FunASR 运行文件 $name（$funasr）" }
}
$asrOut = New-Item -ItemType Directory -Force -Path (Join-Path $Out 'funasr')
Get-ChildItem -LiteralPath $funasr | Copy-Item -Destination $asrOut.FullName -Recurse -Force -ErrorAction Stop
# The Chinese text frontend also looks for ONNX Runtime beside the executable.
Copy-Item -LiteralPath (Join-Path $funasr 'punc/onnxruntime.dll') -Destination $Out -Force
Copy-Item -LiteralPath (Join-Path $Root 'code/lib/rvc/third_party/onnxruntime/LICENSE') -Destination (Join-Path $Out 'LICENSE.ONNXRuntime.txt') -Force
Copy-Item -LiteralPath (Join-Path $Root 'code/lib/rvc/third_party/onnxruntime/ThirdPartyNotices.txt') -Destination (Join-Path $Out 'NOTICES.ONNXRuntime.txt') -Force
Copy-Item (Join-Path $Root 'gsv_cpp/out/bin/LICENSE.OpenJTalk.txt') $Out -Force
Copy-Item (Join-Path $Root 'gsv_cpp/out/bin/LICENSE.g2pk2.txt') $Out -Force
Copy-Item (Join-Path $Root 'gsv_cpp/out/bin/LICENSE.fastText.txt') $Out -Force
foreach ($name in @('sndfile.dll','COPYING.libsndfile')) {
    $source = Join-Path $cpuBin $name
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $Out -Force }
}
$media = Join-Path $cpuBin 'media'
if (Test-Path -LiteralPath $media -PathType Container) {
    $mediaOut = Join-Path $Out 'media'
    New-Item -ItemType Directory -Path $mediaOut -Force | Out-Null
    Get-ChildItem -LiteralPath $media -File | Copy-Item -Destination $mediaOut -Force
}

# ---- OpenMP 运行时 ----
function Find-OnPath([string]$leaf) {
    foreach ($dir in ($env:PATH -split ';')) {
        if (-not $dir) { continue }
        $p = Join-Path $dir $leaf
        if (Test-Path $p) { return $p }
    }
    return $null
}

$iomp = Join-Path $cpuBin "libiomp5md.dll"
if (-not (Test-Path -LiteralPath $iomp)) { $iomp = Find-OnPath "libiomp5md.dll" }
if (-not $iomp) {
    $cand = "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\libiomp5md.dll"
    if (Test-Path $cand) { $iomp = $cand }
}
if (-not $iomp) { throw "找不到 libiomp5md.dll（Intel oneAPI）" }
Copy-Item $iomp $Out -Force
$copied += (Split-Path $iomp -Leaf)

$vcomp = Join-Path $env:WINDIR "System32\VCOMP140.DLL"
if (Test-Path $vcomp) {
    Copy-Item $vcomp $Out -Force
    $copied += "VCOMP140.DLL"
} else {
    Write-Warning "系统里没有 VCOMP140.DLL（VC++ 运行库），目标机器需要装 VC++ 2015-2022 运行库"
}

# ---- README ----
$readme = @"
voc 基础包（唯一 voc.exe；不需要 CUDA / 不需要 Python）

目录结构（把 exe 和模型放在同一个工作区根目录）：
  <workspace>\
  ├─ voc.exe  libiomp5md.dll  VCOMP140.DLL
  ├─ exported_models\longcat_3.5b\   ← 模型（text_encoder.pt / vae_*.pt / dit_lt256_pkg / umt5_spiece.model）
  ├─ audio_text\voices\              ← 音色包
  ├─ input\                          ← 自由文本输入
  └─ out\                            ← 生成结果（自动创建）

启动：双击 voc.exe（GUI）；命令行模式：voc.exe <子命令>（如 voc.exe --help、voc.exe gsv-asr --help）
工作区检测：程序从 exe 所在目录向上最多 8 层找同时含 exported_models 与 audio_text 的目录。

依赖：
  - 本目录的 libiomp5md.dll / VCOMP140.DLL 必须和 exe 放在一起（其它系统 DLL 由 Windows 提供）
  - 不需要 CUDA DLL、不需要 torch_cpu.dll / c10.dll（DiT 已静态编入 exe）
  - CPU 最低 AVX2；AVX512 机器自动用 AVX512 内核（VOC_CPU_ISA=avx512|avx2 可强制）
  - GSV 语音识别使用同目录的 voc_ct2.dll、ctranslate2.dll 与 funasr 子目录。保留这些文件即可在 CPU 上运行五种 Whisper 预设、Nano、Paraformer 与标点。
  - 将已校验的识别权重保存在工作区 downloaded_models 下。可运行 voc.exe gsv-models --group asr 安装或校验权重。
"@
Set-Content -Path (Join-Path $Out "README.txt") -Value $readme -Encoding utf8
$copied += "README.txt"

# ---- 可选 GPU 模块：voc_gpu.dll（ASR）、gsv_gpu.dll ----
$gpuOut = Join-Path (Split-Path $Out -Parent) "gpu"
New-Item -ItemType Directory -Force -Path $gpuOut | Out-Null
$gpuCopied = @()
$gpuSrc = Join-Path $bin "voc_gpu.dll"
if (Test-Path $gpuSrc) { Copy-Item $gpuSrc $gpuOut -Force; $gpuCopied += "voc_gpu.dll" }
$gsvGpu = Join-Path $Root "gsv_cpp/out/bin/gsv_gpu.dll"
if (Test-Path -LiteralPath $gsvGpu -PathType Leaf) {
    Copy-Item -LiteralPath $gsvGpu -Destination $gpuOut -Force
    $gpuCopied += "gsv_gpu.dll"
}
$hubert = Join-Path $Root "gsv_cpp/out/bin/hubert-cu128"
if (Test-Path -LiteralPath (Join-Path $hubert "gsv_hubert_cuda.exe") -PathType Leaf) {
    $hubertOut = Join-Path $gpuOut "hubert-cu128"
    New-Item -ItemType Directory -Force -Path $hubertOut | Out-Null
    Get-ChildItem -LiteralPath $hubert -File -Recurse | ForEach-Object {
        $relative = $_.FullName.Substring($hubert.Length + 1)
        $dest = Join-Path $hubertOut $relative
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest)) | Out-Null
        $prior = Get-Item -LiteralPath $dest -ErrorAction SilentlyContinue
        if (!$prior -or $prior.Length -ne $_.Length -or $prior.LastWriteTimeUtc -ne $_.LastWriteTimeUtc) {
            Copy-Item -LiteralPath $_.FullName -Destination $dest -Force
        }
    }
    $gpuCopied += "hubert-cu128"
}
if ($gpuCopied.Count -gt 0) {
    $gpuReadme = @"
可选 GPU 模块

一、voc_gpu.dll —— GPU 语音识别（whisper CUDA，多架构 sm_75/80/86/89/120，约 210MB）
  拷到 voc.exe 同目录；设置页「模型 → GPU 加速语音识别」开关；缺失/失败自动回退 CPU。
  依赖：NVIDIA 驱动 + cublas64_13.dll（CUDA 13.3 bin\x64）+ VCOMP140.DLL。

二、gsv_gpu.dll —— GPT-SoVITS V5 原生 GPU 合成
  将此文件放在 voc.exe 旁，或通过 GSV_GPU_DLL 指定其绝对路径。选择已安装的 V5 模型和 CUDA 设备即可使用。
  hubert-cu128 包含 LibTorch 2.7.1/CUDA 12.8 的 HuBERT、语义解码和声学推理组件，以及 flash-attention 子目录。将整个目录放在使用它的可执行文件或 gsv_gpu.dll 旁。
"@
    Set-Content -Path (Join-Path $gpuOut "README.txt") -Value $gpuReadme -Encoding utf8
    Write-Host ("已附带 GPU 模块 -> " + $gpuOut + "  (" + ($gpuCopied -join ", ") + ")")
} else {
    Write-Host "（未构建 GPU 模块：-DVOC_BUILD_GPU_MODULE=ON）"
}

Write-Host ""
Write-Host ("已打包 -> " + $Out)
Get-ChildItem $Out | Sort-Object Name | ForEach-Object {
    Write-Host ("  {0,-24} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB))
}
Write-Host ("合计: {0:N0} MB" -f ((Get-ChildItem $Out | Measure-Object Length -Sum).Sum / 1MB))
