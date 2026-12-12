# Run the standalone ONNX Runtime prototype (out/tmp/dml_proto/build/Release/dml_proto.exe)
# over the RVC graphs exported by export_rvc_onnx.py, once per execution provider.
#
# The prototype feeds the exact tensors saved in the golden directory (produced by the
# exporter from real 16 kHz speech), so CPU/DML outputs can be compared against the torch
# reference with compare_onnx_runtime.py.
#
# Usage (from the voc workspace root):
#   pwsh -File code/backend/models/torch/rvc/common/tools/dml/run_ort_proto.ps1
#   pwsh -File code/backend/models/torch/rvc/common/tools/dml/run_ort_proto.ps1 -CpuIters 10 -DmlIters 5
#
# PATH is extended for the duration of this process only (the DirectML ORT package ships
# onnxruntime.dll but no DirectML.dll; DirectML.dll is part of Windows).

param(
    [string]$Proto = "out/tmp/dml_proto/build/Release/dml_proto.exe",
    [string]$OrtDir = "out/tmp/gsv_foxjoy/runtime/dml/runtimes/win-x64/native",
    [string]$OnnxDir = "out/tmp/dml_proto/onnx",
    [string]$GoldenDir = "out/tmp/dml_proto/golden",
    [string]$OutDir = "out/tmp/dml_proto/out",
    [int]$Warmup = 2,
    [int]$CpuIters = 10,
    [int]$DmlIters = 5,
    [string[]]$Models = @("hubert", "rmvpe", "net_g")
)

$ErrorActionPreference = "Stop"
$workspace = (Resolve-Path (Join-Path $PSScriptRoot "../../../../../../../..")).Path
function Resolve-WorkspacePath([string]$path) {
    if ([System.IO.Path]::IsPathRooted($path)) { return $path }
    return (Join-Path $workspace $path)
}

$Proto = Resolve-WorkspacePath $Proto
$OrtDir = Resolve-WorkspacePath $OrtDir
$OnnxDir = Resolve-WorkspacePath $OnnxDir
$GoldenDir = Resolve-WorkspacePath $GoldenDir
$OutDir = Resolve-WorkspacePath $OutDir

if (-not (Test-Path $Proto)) { throw "prototype not built: $Proto" }
if (-not (Test-Path (Join-Path $OrtDir "onnxruntime.dll"))) { throw "onnxruntime.dll not found in $OrtDir" }
$env:PATH = "$OrtDir;" + $env:PATH

$reportPath = Join-Path $OnnxDir "export_report.json"
$report = Get-Content $reportPath -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force $OutDir | Out-Null

# golden input name -> graph input name; int64 graph inputs per model.
$feedMap = @{
    hubert = @(@{ golden = "hubert_input"; input = "input_values" })
    rmvpe  = @(@{ golden = "rmvpe_mel"; input = "mel" })
    net_g  = @(
        @{ golden = "phone"; input = "phone" }
        @{ golden = "phone_lengths"; input = "phone_lengths" }
        @{ golden = "pitch"; input = "pitch" }
        @{ golden = "pitchf"; input = "pitchf" }
        @{ golden = "sid"; input = "sid" }
        @{ golden = "z_noise"; input = "z_noise" }
        @{ golden = "src_noise"; input = "src_noise" }
    )
}
$int64Map = @{ hubert = ""; rmvpe = ""; net_g = "phone_lengths,pitch,sid" }

$results = @()
foreach ($model in $Models) {
    if (-not $feedMap.ContainsKey($model)) { throw "unknown model: $model" }
    $golden = $report.$model.golden
    if ($null -eq $golden) { throw "export report has no golden tensors for $model (rerun the exporter with --golden-dir)" }
    $onnx = Join-Path $OnnxDir $report.$model.file
    if (-not (Test-Path $onnx)) { throw "missing graph: $onnx" }

    $feedArgs = @()
    foreach ($entry in $feedMap[$model]) {
        $meta = $golden.($entry.golden)
        if ($null -eq $meta) { throw "missing golden tensor $($entry.golden) for $model" }
        $shape = ($meta.shape -join "x")
        $path = Join-Path $GoldenDir $meta.file
        $feedArg = ($entry.input) + "=" + $path + ":" + $shape
        $feedArgs += @("--feed", $feedArg)
    }
    # Always pass the DLL by absolute path: Windows resolves a bare "onnxruntime.dll"
    # from C:/Windows/System32 first (Windows ML ships ONNX Runtime 1.17.1 there), which
    # would shadow the DirectML 1.20.1 package.
    $extra = @("--onnx", $onnx, "--out-dir", $OutDir, "--warmup", "$Warmup",
               "--ort-dll", (Join-Path $OrtDir "onnxruntime.dll"))
    if ($int64Map[$model] -ne "") { $extra += @("--int64", $int64Map[$model]) }

    foreach ($ep in @("cpu", "dml")) {
        $iters = if ($ep -eq "cpu") { $CpuIters } else { $DmlIters }
        $log = Join-Path $OutDir ("log_" + $model + "_" + $ep + ".txt")
        Write-Host "[run] model=$model ep=$ep iters=$iters log=$log"
        $args = @("--ep", $ep, "--tag", $model, "--iters", "$iters") + $extra + $feedArgs
        & $Proto @args 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0) { throw "dml_proto failed for model=$model ep=$ep (exit $LASTEXITCODE), see $log" }
        $timing = Select-String -Path $log -Pattern "^TIMING " | Select-Object -Last 1
        $results += [pscustomobject]@{ model = $model; ep = $ep; log = $log; timing = $timing.Line }
    }
}
Write-Host ""
Write-Host "=== summary ==="
$results | ForEach-Object { Write-Host ("{0,-8} {1,-4} {2}" -f $_.model, $_.ep, $_.timing) }
