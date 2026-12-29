$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONPATH='lab/apple;lab/cartesian;lab/rua;lab/dual;pilot;lab/layout;lab/scale;lab/labels;tmp/zero/ura;pilot/zero;tmp/lr_av15;tmp/lr_deps'
$python = if ($env:BURGER_PYTHON) { $env:BURGER_PYTHON } else { 'python' }
Push-Location -LiteralPath (Resolve-Path -LiteralPath "$PSScriptRoot\..\..")
try {
    & $python -B -u lab/apple/apple_resume.py @args
    $rc = $LASTEXITCODE
} finally { Pop-Location }
exit $rc
