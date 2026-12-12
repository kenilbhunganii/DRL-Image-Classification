# Starts the Image Classification Lab dashboard (frontend + backend run in ONE Python process).
# Usage (PowerShell, from anywhere):   .\run_frontend.ps1        [-Port 8501]
param([int]$Port = 8501)

Set-Location -Path $PSScriptRoot

$activate = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $activate) {
    . $activate
} else {
    Write-Host "No .venv found in $PSScriptRoot. Create one first:  python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

python -c "import streamlit, plotly, torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing missing dependencies from requirements.txt ..." -ForegroundColor Cyan
    python -m pip install -r requirements.txt
}

Write-Host "Opening http://localhost:$Port  (press Ctrl+C in this window to stop)" -ForegroundColor Green
python -m streamlit run app/streamlit_app.py --server.port $Port
