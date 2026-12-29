param(
  [Parameter(Position=0,Mandatory=$true)][ValidateSet("teacher","observe","station_check","prefix","registry","physical","retry","annotate","check_lex","contrasts","assemble","photos","showcase","tests","rerender","accept")] [string]$Program,
  [Parameter(Position=1,ValueFromRemainingArguments=$true)][string[]]$Options
)
$ErrorActionPreference="Stop"
$base=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$sim = if ($env:BURGER_PYTHON) { $env:BURGER_PYTHON } else { 'python' }
$exe=if ($env:BURGER_PYTHON){$env:BURGER_PYTHON} elseif (Test-Path -LiteralPath $sim){$sim} else {(Get-Command python).Source}
function Invoke-ScaleExperiment([string]$Name,[string[]]$ArgList) {
  $start=[System.Diagnostics.ProcessStartInfo]::new()
  $start.FileName=$exe
  $start.WorkingDirectory=$base
  $start.UseShellExecute=$false
  $start.Environment["PYTHONPATH"]="lab/dual;pilot;lab/layout;lab/scale;lab/labels"
  $start.Environment["PYTHONUTF8"]="1"
  $start.Environment["HF_HUB_OFFLINE"]="1"
  $start.Environment["OPENBLAS_NUM_THREADS"]="1"
  $start.Environment["OMP_NUM_THREADS"]="1"
  $argv=@("-B","-u")
  if ($Name -eq "tests") {
    $argv+=@("-m","unittest","scalelex.tests.test_scalelex","counterpairs.tests.test_counterpairs")
  } else { $argv+="lab/scale/$Name.py" }
  foreach ($word in ($argv+$ArgList)) {if ($null -ne $word){$start.ArgumentList.Add($word)}}
  $proc=[System.Diagnostics.Process]::Start($start)
  $proc.WaitForExit()
  if ($proc.ExitCode -ne 0) {throw "$Name failed with exit code $($proc.ExitCode)"}
}
if ($Program -eq "accept") {
  Invoke-ScaleExperiment tests @()
  Invoke-ScaleExperiment station_check @()
  Invoke-ScaleExperiment annotate @("--offline-check")
  Invoke-ScaleExperiment assemble @()
  Invoke-ScaleExperiment showcase @()
} else {Invoke-ScaleExperiment $Program $Options}
