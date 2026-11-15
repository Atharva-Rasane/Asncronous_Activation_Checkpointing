param([int]$Steps = 120, [switch]$SkipBuild, [int]$PoolSlots = 18, [int]$SequenceLength = 1024, [string]$Model = 'd36',
      [switch]$FullReplay, [switch]$CudaGraphs, [switch]$BackwardPriority, [switch]$Paired,
      [int]$PrefetchDistance = 1, [ValidateSet('optimal','spread')][string]$CheckpointLayout = 'optimal', [string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$experimentRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $experimentRoot '.venv/Scripts/python.exe'
$executable = Join-Path $experimentRoot 'build/benchmark.exe'
$suffix = if ($FullReplay) { '' } else { '_early_stop' }
if ($CudaGraphs) { $suffix += '_graphs' }
if ($BackwardPriority) { $suffix += '_priority' }
if ($CheckpointLayout -ne 'optimal') { $suffix += "_$CheckpointLayout" }
if ($PrefetchDistance -ne 1) { $suffix += "_lookahead_$PrefetchDistance" }
$results = if ($OutputDirectory) { [IO.Path]::GetFullPath($OutputDirectory) } else { Join-Path $experimentRoot "results/context_${SequenceLength}_${Model}${suffix}" }
if ($Paired -and $CudaGraphs) { throw 'Paired comparison currently uses eager execution.' }
$common = @('--model', $Model, '--sequence-length', $SequenceLength, '--steps', $Steps)
if (-not $FullReplay) { $common += '--replay-early-stop' }
if ($CudaGraphs) { $common += '--cuda-graphs' }
if (-not $SkipBuild) { & "$PSScriptRoot/build.ps1" }
& $executable --mode base @common --output "$results/base"
if ($LASTEXITCODE -ne 0) { throw 'Baseline failed.' }
& $python "$PSScriptRoot/solve.py" --costs "$results/base/costs.csv" --output $results --pool-slots $PoolSlots --separate-pools --prefetch-distance $PrefetchDistance --checkpoint-layout $CheckpointLayout
if ($LASTEXITCODE -ne 0) { throw 'Checkmate solve failed.' }
foreach ($mode in @('sync', 'async')) {
    $extra = @()
    if ($mode -eq 'async') {
        if ($BackwardPriority) { $extra += '--backward-priority' }
        if ($Paired) { $extra += @('--compare-plan', "$results/sync.plan") }
    }
    & $executable --mode $mode @common @extra --plan "$results/$mode.plan" --output "$results/$mode"
    if ($LASTEXITCODE -ne 0) { throw "$mode failed." }
}
& $python "$PSScriptRoot/analyze.py" --results $results
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
