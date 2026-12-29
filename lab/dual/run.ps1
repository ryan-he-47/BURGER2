# Run from the repo with PowerShell 7. This entry point does not install packages or train models.
param(
    [Parameter(Position=0,Mandatory=$true)]
    [ValidateSet('batch','synthesize','language','side','stress','band','grasp','movie',
        'band_movie','policy','report','reproduce','checks','resample','retime','tests')]
    [string]$Program,
    [Parameter(Position=1,ValueFromRemainingArguments=$true)]
    [string[]]$Options
)
$ErrorActionPreference = 'Stop'
$base = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$sim = if ($env:BURGER_PYTHON) { $env:BURGER_PYTHON } else { 'python' }
$pythonPath = if ($env:BURGER_PYTHON) { $env:BURGER_PYTHON }
    elseif (Test-Path -LiteralPath $sim) { $sim }
    else { (Get-Command python -ErrorAction Stop).Source }
$start = [System.Diagnostics.ProcessStartInfo]::new()
$start.FileName = $pythonPath
$start.WorkingDirectory = $base
$start.UseShellExecute = $false
$start.Environment['PYTHONUTF8'] = '1'
$start.Environment['OPENBLAS_NUM_THREADS'] = '1'
$start.Environment['OMP_NUM_THREADS'] = '1'
$start.Environment['HF_HUB_OFFLINE'] = '1'
$start.Environment['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
$start.Environment['HF_HOME'] = Join-Path $base 'tmp/hf_cache'
$start.Environment['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
$start.Environment['TRANSFORMERS_VERBOSITY'] = 'error'
$imports = @('lab/dual','pilot','lab/layout')
if ($Program -in @('policy','checks') -or ($Program -eq 'batch' -and '--pack' -in $Options)) {
    $imports += @('tmp/zero/transformers_deps','tmp/zero/ura','pilot/zero','tmp/lr_av15','tmp/lr_deps')
}
$start.Environment['PYTHONPATH'] = (($imports | ForEach-Object { Join-Path $base $_ } |
    Where-Object {Test-Path -LiteralPath $_}) -join ';')
$start.ArgumentList.Add('-u')
$start.ArgumentList.Add('-B')
$start.ArgumentList.Add("lab/dual/$Program.py")
foreach ($option in $Options) { $start.ArgumentList.Add($option) }
$child = [System.Diagnostics.Process]::Start($start)
$child.WaitForExit()
if ($child.ExitCode -ne 0) { throw "$Program exited with code $($child.ExitCode)" }
