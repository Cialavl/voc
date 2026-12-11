# rvc_cpp test runner: build and run every rvc_test_* executable.
# Usage:
#   powershell -ExecutionPolicy Bypass -File rvc_cpp\scripts\run_tests.ps1
#   powershell -ExecutionPolicy Bypass -File rvc_cpp\scripts\run_tests.ps1 -Filter netg,hubert
param(
    [string[]]$Filter = @(),
    [string]$BuildDir = "rvc_cpp/out/build",
    [int]$Parallel = 12
)

$ErrorActionPreference = "Stop"
$scriptRoot = $PSScriptRoot
$root = Split-Path -Parent (Split-Path -Parent $scriptRoot)
Set-Location $root

$targets = @()
foreach ($name in @("audio", "protocol", "index", "netg", "hubert", "rmvpe", "pipeline")) {
    if ($Filter.Count -gt 0 -and $Filter -notcontains $name) { continue }
    $exe = Join-Path $root "rvc_cpp/out/bin/rvc_test_$name.exe"
    $targets += [pscustomobject]@{ Name = $name; Target = "rvc_test_$name"; Exe = $exe }
}

Write-Host "== build test targets ==" -ForegroundColor Cyan
foreach ($t in $targets) {
    cmake --build $BuildDir --config Release --target $t.Target --parallel $Parallel | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[BUILD FAILED] $($t.Name)" -ForegroundColor Red
        exit 1
    }
}

Write-Host "== run tests ==" -ForegroundColor Cyan
$failed = @()
foreach ($t in $targets) {
    if (-not (Test-Path $t.Exe)) {
        Write-Host "[SKIP] $($t.Name): executable not found" -ForegroundColor Yellow
        continue
    }
    Write-Host "--- $($t.Name) ---" -ForegroundColor Gray
    & $t.Exe
    if ($LASTEXITCODE -ne 0) {
        $failed += $t.Name
    }
}

Write-Host ""
if ($failed.Count -eq 0) {
    Write-Host "ALL TESTS PASSED" -ForegroundColor Green
    exit 0
}
Write-Host ("FAILED: " + ($failed -join ", ")) -ForegroundColor Red
exit 1
