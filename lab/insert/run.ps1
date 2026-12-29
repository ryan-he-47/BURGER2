param(
  [Parameter(Mandatory=$true,Position=0)]
  [ValidateSet("accept","augment","followup","replay","trial","verify","sensors","render","bridge","sideface","calibrate","clearance","panel","relocate","handoff","conversion","ranges","native_replay","audit","pack","hub","media_check","table_export","table_replay","check","portable","libero9")]
  [string]$Program,
  [Parameter(Position=1,ValueFromRemainingArguments=$true)][string[]]$Options
)
$ErrorActionPreference="Stop"
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../..")).Path
$native=Join-Path $root 'tmp/id/runtime/Scripts/python.exe'
$aux=if($env:BURGER_PYTHON){$env:BURGER_PYTHON}else{'python'}
function Invoke-InsertStep([string]$Module,[string[]]$Arguments) {
    $py=if($Module -in @("media_check","table_export","hub","check","portable") -or ($Module -eq "conversion" -and $Arguments -contains "read")){$aux}else{$native}
    if(-not (Test-Path -LiteralPath $py)){throw "Missing Python runtime $py"}
    $start=[System.Diagnostics.ProcessStartInfo]::new()
    $start.WorkingDirectory=$root
    $start.FileName=$py
    $start.UseShellExecute=$false
    $start.Environment["PYTHONPATH"]="lab/id;lab/insert"
    $start.Environment["HF_HUB_OFFLINE"]="1"
    $start.Environment["HF_DATASETS_OFFLINE"]="1"
    $start.Environment["PYTHONUTF8"]="1"
    $start.Environment["OPENBLAS_NUM_THREADS"]="1"
    $start.Environment["OMP_NUM_THREADS"]="1"
    foreach ($word in (@("-B","-u","lab/insert/$Module.py")+$Arguments)) {
        if ($null -ne $word) {$start.ArgumentList.Add($word)}
    }
    $proc=[System.Diagnostics.Process]::Start($start)
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) {throw "$Module failed with exit code $($proc.ExitCode)"}
}
switch ($Program) {
    "accept" {
        Invoke-InsertStep verify @("--source")
        Invoke-InsertStep audit @()
        Invoke-InsertStep sensors @("paired")
        Invoke-InsertStep pack @("--zip")
        Invoke-InsertStep augment @("report")
        Invoke-InsertStep media_check @()
        Invoke-InsertStep hub @()
        Invoke-InsertStep check @("output/scale/insert/dataset")
        Invoke-InsertStep evidence @()
    }
    "augment" {
        if(-not $Options){throw "Supply a demo number, e.g. ./lab/insert/run.ps1 augment 2 --pattern heart"}
        foreach($stage in "run","confirm","report") {
            Invoke-InsertStep augment (@($stage)+$Options)
        }
    }
    "followup" {
        foreach($stage in "run","confirm","report"){Invoke-InsertStep augment @($stage)}
    }
    "replay" {Invoke-InsertStep verify $Options}
    "check" {Invoke-InsertStep check @("output/scale/insert/dataset")}
    default {Invoke-InsertStep $Program $Options}
}
