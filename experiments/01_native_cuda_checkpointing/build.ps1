param([switch]$Smoke, [switch]$Upstream, [switch]$Identical, [switch]$TransformerFp32, [switch]$MixedPrecision, [switch]$TinyAsync, [switch]$TinySimt, [switch]$TinyHybrid, [switch]$TinyFp32, [switch]$TinyFp32Tf32Backward, [switch]$TinyFp16SimtRecovery, [switch]$TinyFp16SimtSmallTile, [switch]$TinyFp16SimtLargeTile, [switch]$TinyFp16FusedPair, [switch]$OneLayerCycles, [switch]$PersistentProbe)
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio C++ Build Tools are required.' }
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $installation) { throw 'No Visual Studio C++ toolchain found.' }
$developerCommand = Join-Path $installation 'Common7\Tools\VsDevCmd.bat'
$environmentLines = & $env:ComSpec /d /c "call `"$developerCommand`" -arch=x64 -host_arch=x64 >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the C++ build environment.' }
foreach ($line in $environmentLines) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
# Vendored dependencies live in <repo>/third_party (see third_party/README.md).
$thirdParty = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../third_party'))
$sourceRoot = Join-Path $thirdParty 'llm.c'
$buildRoot = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
Push-Location $buildRoot
try {
    $source = Join-Path $PSScriptRoot 'src/benchmark.cu'
    $output = Join-Path $buildRoot 'benchmark.exe'
    $precisionOptions = @('-DENABLE_BF16')
    if ($Identical) {
        $source = Join-Path $PSScriptRoot 'src/identical_layers.cu'
        $output = Join-Path $buildRoot 'identical_layers.exe'
    }
    if ($TransformerFp32) {
        $source = Join-Path $PSScriptRoot 'src/benchmark.cu'
        $output = Join-Path $buildRoot 'benchmark_fp32.exe'
        $precisionOptions = @('-DENABLE_FP32')
    }
    if ($Upstream) {
        $source = Join-Path $sourceRoot 'train_gpt2.cu'
        $output = Join-Path $buildRoot 'train_gpt2.exe'
    }
    if ($Smoke) {
        $source = Join-Path $PSScriptRoot 'src/smoke.cu'
        $output = Join-Path $buildRoot 'smoke.exe'
    }
    # Include the Windows stat declarations before upstream's POSIX compatibility macros.
    if ($MixedPrecision) {
        $source = Join-Path $PSScriptRoot 'src/identical_layers.cu'
        $output = Join-Path $buildRoot 'mixed_precision.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP8_FORWARD')
    }
    if ($TinyAsync) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_async.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP8_FORWARD')
    }
    if ($TinySimt) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_simt.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP8_FORWARD', '-DENABLE_CUDA_CORE_FORWARD')
    }
    if ($TinyHybrid) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_hybrid.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP8_FORWARD', '-DENABLE_CUDA_CORE_FORWARD', '-DENABLE_HYBRID_RECONSTRUCTION')
    }
    if ($TinyFp32) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp32.exe'
        $precisionOptions = @('-DENABLE_FP32')
    }
    if ($TinyFp32Tf32Backward) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp32_tf32_backward.exe'
        $precisionOptions = @('-DENABLE_FP32', '-DENABLE_FP32_TF32_BACKWARD')
    }
    if ($TinyFp16SimtRecovery) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp16_simt_recovery.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP16_SIMT_RECOVERY')
    }
    if ($TinyFp16SimtSmallTile) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp16_simt_small_tile.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP16_SIMT_RECOVERY', '-DENABLE_FP16_SIMT_RECOVERY_SMALL_TILE')
    }
    if ($TinyFp16SimtLargeTile) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp16_simt_large_tile.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP16_SIMT_RECOVERY', '-DENABLE_FP16_SIMT_RECOVERY_LARGE_TILE')
    }
    if ($TinyFp16FusedPair) {
        $source = Join-Path $PSScriptRoot 'src/tiny_async.cu'
        $output = Join-Path $buildRoot 'tiny_fp16_fused_pair.exe'
        $precisionOptions = @('-DENABLE_FP16', '-DENABLE_FP16_FUSED_PAIR')
    }
    if ($OneLayerCycles) {
        $source = Join-Path $PSScriptRoot 'src/one_layer_cycles.cu'
        $output = Join-Path $buildRoot 'one_layer_cycles.exe'
        $precisionOptions = @()
    }
    if ($PersistentProbe) {
        $source = Join-Path $PSScriptRoot 'src/persistent_probe.cu'
        $output = Join-Path $buildRoot 'persistent_probe.exe'
        $precisionOptions = @()
    }
    & nvcc -O3 --use_fast_math -std=c++17 --pre-include sys/stat.h -arch=sm_89 @precisionOptions -I (Join-Path $sourceRoot 'dev') -I $sourceRoot -I $thirdParty -I (Join-Path $thirdParty 'cutlass/include') $source -lcublas -lcublasLt -lnvml -lcuda -o $output
    if ($LASTEXITCODE -ne 0) { throw 'CUDA compilation failed.' }
    Write-Output "Built $output"
} finally { Pop-Location }

