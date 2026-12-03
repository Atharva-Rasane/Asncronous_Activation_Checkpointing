$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $installation) { throw 'Visual Studio C++ Build Tools required.' }
$developerCommand = Join-Path $installation 'Common7\Tools\VsDevCmd.bat'
$environmentLines = & $env:ComSpec /d /c "call `"$developerCommand`" -arch=x64 -host_arch=x64 >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize C++ build environment.' }
foreach ($line in $environmentLines) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$thirdParty = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../../third_party'))
$buildRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../build'))
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
Push-Location $buildRoot
try {
    & nvcc -O3 --use_fast_math -std=c++17 --pre-include sys/stat.h -arch=sm_89 -DENABLE_BF16 -I "$thirdParty/llm.c/dev" -I "$thirdParty/llm.c" -I "$thirdParty" "$PSScriptRoot/benchmark.cu" -lcublas -lcublasLt -lnvml -lcuda -o "$buildRoot/benchmark.exe"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA compilation failed.' }
} finally { Pop-Location }
