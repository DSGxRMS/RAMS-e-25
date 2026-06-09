$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = "python"

New-Item -ItemType Directory -Force -Path (Join-Path $root "runtime") | Out-Null
Remove-Item -Force -ErrorAction SilentlyContinue `
    (Join-Path $root "runtime\state.json"), `
    (Join-Path $root "runtime\samples.npz"), `
    (Join-Path $root "runtime\routes.json")

Start-Process powershell -WorkingDirectory $root -ArgumentList @(
    "-NoExit",
    "-Command",
    "$python sampler_worker.py"
)

Start-Sleep -Milliseconds 400

Start-Process powershell -WorkingDirectory $root -ArgumentList @(
    "-NoExit",
    "-Command",
    "$python connector_worker.py"
)

Start-Sleep -Milliseconds 400

Start-Process powershell -WorkingDirectory $root -ArgumentList @(
    "-NoExit",
    "-Command",
    "$python visualizer.py"
)

Write-Host "Started sampler_worker.py, connector_worker.py, and visualizer.py in separate terminals."
