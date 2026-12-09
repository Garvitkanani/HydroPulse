# run_all.ps1 -- set up, train, evaluate and test HydroPulse-SVR (v1.3).
#
# Usage (from the 05_Code folder, Windows PowerShell 5.1 or PowerShell 7):
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1          # flexible versions (requirements.txt)
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Lock    # exact versions (requirements-lock.txt)
#
# Input datasets are in .\data (paths are set in config.py).
param([switch]$Lock)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"

$venv = Join-Path $PSScriptRoot ".venv"
$py = Join-Path $venv "Scripts\python.exe"

function Invoke-Step {
    param([string]$Title, [string[]]$PyArgs)
    Write-Host ""
    Write-Host "=== $Title ===" -ForegroundColor Cyan
    & $py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed (exit code $LASTEXITCODE): $Title" }
}

# 1. Virtual environment
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host "Creating virtual environment in .venv"
    if (Get-Command python -ErrorAction SilentlyContinue) { & python -m venv $venv }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv $venv }
    else { throw "Python 3 was not found on PATH. Install Python 3.10 or newer first." }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $py)) { throw "Could not create .venv" }
}

# 2. pip may be missing from an older .venv; add it if so
& $py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"
if ($LASTEXITCODE -ne 0) { Invoke-Step "Installing pip (ensurepip)" @("-m", "ensurepip", "--upgrade") }

# 3. Dependencies
$req = if ($Lock) { "requirements-lock.txt" } else { "requirements.txt" }
Invoke-Step "Installing $req" @("-m", "pip", "install", "-r", $req)

# 4. Pipeline: train, evaluate, test
Invoke-Step "Training (train_model.py)" @("-X", "utf8", "train_model.py")
Invoke-Step "Extended evaluation (evaluation.py)" @("-X", "utf8", "evaluation.py")
Invoke-Step "Unit tests" @("-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-v")

Write-Host ""
Write-Host "All steps finished. Start the dashboard with:" -ForegroundColor Green
Write-Host "    .\.venv\Scripts\python.exe -m streamlit run dashboard.py"
Write-Host "and open http://localhost:8501"
