# Re-train for usable face results (adjust epochs if you have GPU / time).
# Run from project root:  .\scripts\retrain_for_quality.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path .\venv\Scripts\python.exe)) {
    Write-Host "Create venv first: py -3.12 -m venv venv ; .\venv\Scripts\pip install -r requirements.txt"
    exit 1
}

$py = ".\venv\Scripts\python.exe"

# Clear sample cap for full dataset (PowerShell: remove env var if set)
Remove-Item Env:MAX_DATASET_SAMPLES -ErrorAction SilentlyContinue

$env:VAE_EPOCHS = if ($env:VAE_EPOCHS) { $env:VAE_EPOCHS } else { "25" }
$env:DDPM_EPOCHS = if ($env:DDPM_EPOCHS) { $env:DDPM_EPOCHS } else { "20" }

Write-Host "VAE epochs=$($env:VAE_EPOCHS) DDPM epochs=$($env:DDPM_EPOCHS) (override with env vars)"
& $py train_vae.py
& $py train_ddpm.py
& $py optimize_beta.py
& $py compare_outputs.py --index 0 --output results\compare_after_quality_train.png
Write-Host "Done. Open results\compare_after_quality_train.png"
