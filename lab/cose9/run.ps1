param(
  [Parameter(Position=0,Mandatory=$true)]
  [ValidateSet("c9data","c9model","probe9","generate9","curate9","stress9","review9","station9","atlas9","movie9","cameras9","request9","verify9")]
  [string]$Program,
  [Parameter(Position=1,ValueFromRemainingArguments=$true)][string[]]$Options
)
$ErrorActionPreference="Stop"
$base=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$sim = if ($env:BURGER_PYTHON) { $env:BURGER_PYTHON } else { 'python' }
$exe=if ($env:BURGER_PYTHON){$env:BURGER_PYTHON} elseif (Test-Path -LiteralPath $sim){$sim} else {(Get-Command python).Source}
$start=[System.Diagnostics.ProcessStartInfo]::new()
$start.FileName=$exe
$start.WorkingDirectory=$base
$start.UseShellExecute=$false
$start.Environment["PYTHONPATH"]="lab/cose9;lab/dual;pilot;lab/layout;lab/scale;lab/sketch"
$start.Environment["PYTHONUTF8"]="1"
$start.Environment["HF_HUB_OFFLINE"]="1"
$start.Environment["OPENBLAS_NUM_THREADS"]="1"
$start.Environment["OMP_NUM_THREADS"]="1"
foreach ($word in (@("-B","-u","lab/cose9/$Program.py")+$Options)) {
    if($null -ne $word){$start.ArgumentList.Add($word)}
}
$proc=[System.Diagnostics.Process]::Start($start)
$proc.WaitForExit()
if ($proc.ExitCode -ne 0) {throw "$Program failed with exit code $($proc.ExitCode)"}
