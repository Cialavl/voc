# package_cpu.ps1 —— 打包 voc 发行目录（唯一 voc.exe + 可选运行时模块；默认 dist\voc，不再区分 CPU/GPU 目录）
#
# 用法（工程只有一个构建模式：release）：
#   在 code 目录执行 cmake --workflow --preset release
#   回到项目根目录后执行打包脚本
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
if (-not $Out) { $Out = Join-Path $Root "dist\voc" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$bin = Join-Path $Root "out\bin"
# 单一构建模式：release 预设的产物目录就是 out\bin（旧的 cpu-release/out\cpu 预设已删除）
$cpuBin = $bin
$gpuDeps = "  - cublas64_13.dll（CUDA Toolkit 13.3 的 bin\x64，需在 PATH 或与本模块同目录）
  - VCOMP140.DLL（VC++ 运行库，系统通常自带）
  - NVIDIA 驱动（nvcuda.dll）"
$exes = @("voc.exe")

$copied = @()
foreach ($name in $exes) {
    $src = Join-Path $cpuBin $name
    if (-not (Test-Path -LiteralPath $src)) { throw "缺少 $src（在 code 目录执行 cmake --workflow --preset release）" }
    Copy-Item $src $Out -Force
    $copied += $name
}
Copy-Item 'C:\Cpp_Libs\mt\lib\Release\tojyutping\licenses\LICENSE' (Join-Path $Out 'LICENSE.ToJyutping.txt') -Force -ErrorAction SilentlyContinue
Copy-Item (Join-Path $Root 'code/resources/gsv/LICENSE') (Join-Path $Out 'LICENSE.GPT-SoVITS.txt') -Force
# 统一 GPU DLL 由 release 工作流生成，优先使用原始 GPU 构建产物。
$gpuBin = Join-Path $Root 'out\gpu\bin'
$moduleDir = if (Test-Path -LiteralPath (Join-Path $gpuBin 'voc_inference_gpu.dll') -PathType Leaf) {
    $gpuBin
} else {
    $cpuBin
}
Copy-Item -LiteralPath (Join-Path $moduleDir 'voc_inference_gpu.dll') -Destination $Out -Force
$copied += 'voc_inference_gpu.dll'
foreach ($name in @('ctranslate2.dll', 'cublas64_13.dll', 'cublasLt64_13.dll',
                    'cudart64_13.dll', 'nvrtc64_130_0.dll', 'nvrtc-builtins64_133.dll', 'libiomp5md.dll')) {
    $source = Join-Path $moduleDir $name
    if (Test-Path -LiteralPath $source -PathType Leaf) {
        Copy-Item -LiteralPath $source -Destination $Out -Force
    }
}

$funasr = Join-Path $bin 'funasr'
$funasrNeeded = @('llama-funasr-cli.exe', 'llama-funasr-paraformer.exe', 'punc/sherpa-onnx-c-api.dll', 'punc/onnxruntime.dll')
$funasrMissing = @($funasrNeeded | Where-Object { -not (Test-Path -LiteralPath (Join-Path $funasr $_) -PathType Leaf) })
if ($funasrMissing.Count -eq 0) {
    $asrOut = New-Item -ItemType Directory -Force -Path (Join-Path $Out 'funasr')
    Get-ChildItem -LiteralPath $funasr | Copy-Item -Destination $asrOut.FullName -Recurse -Force -ErrorAction Stop
    # The Chinese text frontend also looks for ONNX Runtime beside the executable.
    Copy-Item -LiteralPath (Join-Path $funasr 'punc/onnxruntime.dll') -Destination $Out -Force
    $copied += "funasr"
} else {
    Write-Warning ("跳过 FunASR 运行文件（缺少 " + ($funasrMissing -join ', ') + "）：Nano/Paraformer 与标点不可用，Whisper/CT2 不受影响")
}
# ONNX Runtime 许可来自 C:Cpp_Libs 的预编译包（仓库不再 vendored 头文件/许可）
$ortLicenses = "C:/Cpp_Libs/mt/lib/Release/onnxruntime/licenses"
if (Test-Path -LiteralPath (Join-Path $ortLicenses 'LICENSE')) {
    Copy-Item -LiteralPath (Join-Path $ortLicenses 'LICENSE') -Destination (Join-Path $Out 'LICENSE.ONNXRuntime.txt') -Force
    Copy-Item -LiteralPath (Join-Path $ortLicenses 'ThirdPartyNotices.txt') -Destination (Join-Path $Out 'NOTICES.ONNXRuntime.txt') -Force
} else {
    Write-Warning "找不到 ONNX Runtime 许可（$ortLicenses）"
}
foreach ($license in @('LICENSE.OpenJTalk.txt','LICENSE.g2pk2.txt','LICENSE.fastText.txt')) {
    foreach ($origin in @($Root, (Join-Path $Root 'gsv_cpp/out/bin'))) {
        $source = Join-Path $origin $license
        if (Test-Path -LiteralPath $source -PathType Leaf) {
            Copy-Item -LiteralPath $source -Destination $Out -Force
            break
        }
    }
}
foreach ($name in @('sndfile.dll','COPYING.libsndfile')) {
    $source = Join-Path $cpuBin $name
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $Out -Force }
}
$media = Join-Path $cpuBin 'media'
if (Test-Path -LiteralPath $media -PathType Container) {
    $mediaOut = Join-Path $Out 'media'
    New-Item -ItemType Directory -Path $mediaOut -Force | Out-Null
    Get-ChildItem -LiteralPath $media -File -Exclude gsv_hubert_audio.dll |
        Copy-Item -Destination $mediaOut -Force
}

# ---- OpenMP 运行时：不随包分发 ----
# exe 的 OpenMP 运行时（libiomp5md.dll）由目标机已安装的 Intel 运行库提供；
# VCOMP140.DLL 属于系统 VC++ 运行库、exe 也不直接导入，两者都不再打包。
$iompOnPath = $false
foreach ($dir in ($env:PATH -split ';')) {
    if ($dir -and (Test-Path (Join-Path $dir 'libiomp5md.dll'))) { $iompOnPath = $true; break }
}
if (-not $iompOnPath) {
    Write-Warning "当前 PATH 里没有 libiomp5md.dll：目标机需要安装 Intel oneAPI 运行时（或把该 DLL 放到 exe 同目录/PATH）"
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
  - 其它系统 DLL 由 Windows 提供；OpenMP 运行时 libiomp5md.dll 由目标机已装的 Intel oneAPI 运行时提供
    （本包不再附带 libiomp5md.dll / VCOMP140.DLL；若目标机没有，把 libiomp5md.dll 放到 exe 同目录即可）
  - 不需要 CUDA DLL、不需要 torch_cpu.dll / c10.dll（DiT 已静态编入 exe）
  - CPU 最低 AVX2；AVX512 机器自动用 AVX512 内核（VOC_CPU_ISA=avx512|avx2 可强制）
  - GSV 语音识别使用 voc_inference_gpu.dll 中的 CTranslate2 能力，FunASR 使用 funasr 子目录。
  - voc_inference_gpu.dll 由主程序按需加载。GPU 版集合 Whisper CUDA、GSV、RVC 和训练能力。
  - 将已校验的识别权重保存在工作区 downloaded_models 下。可运行 voc.exe gsv-models --group asr 安装或校验权重。
"@
Set-Content -Path (Join-Path $Out "README.txt") -Value $readme -Encoding utf8
$copied += "README.txt"

$hubert = Join-Path $Root "gsv_cpp/out/bin/hubert-cu128"
if (Test-Path -LiteralPath (Join-Path $hubert "gsv_hubert_cuda.exe") -PathType Leaf) {
    $hubertOut = Join-Path $Out "hubert-cu128"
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
    $copied += "hubert-cu128"
}
Write-Host ""
Write-Host ("已打包 -> " + $Out)
Get-ChildItem $Out | Sort-Object Name | ForEach-Object {
    Write-Host ("  {0,-24} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB))
}
Write-Host ("合计: {0:N0} MB" -f ((Get-ChildItem $Out | Measure-Object Length -Sum).Sum / 1MB))
