<#
.SYNOPSIS
    One-shot setup. Everything lands inside this folder.

.DESCRIPTION
    Creates .venv, installs dependencies, downloads models and the llama.cpp
    CUDA binaries, and generates the test fixtures. Nothing is written to
    ~/.cache, %LOCALAPPDATA% or any other machine-wide location, so the folder
    can be zipped and sent, and deleting it reclaims every byte.

    Requires: uv (https://docs.astral.sh/uv/), an NVIDIA driver, and ffmpeg on
    PATH for audio formats other than WAV.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

.EXAMPLE
    # Skip the 5 GB language model (code and tests only)
    powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -NoModels
#>
[CmdletBinding()]
param(
    [switch]$NoModels,
    [switch]$NoFixtures,
    [switch]$WithVlm
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== meai setup ===" -ForegroundColor Cyan
Write-Host "    root: $Root"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host @"

uv is not installed. It manages the Python version and the virtualenv.

    powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

Then re-run this script.
"@ -ForegroundColor Yellow
    exit 1
}

# Keep every uv-managed artefact inside the repo.
$env:UV_CACHE_DIR = Join-Path $Root "vendor\uv-cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root "vendor\python"
$env:UV_PROJECT_ENVIRONMENT = Join-Path $Root ".venv"

Write-Host "`n[1/4] Python environment" -ForegroundColor Cyan
uv sync --extra fixtures --extra dev
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

$Python = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "`n[2/4] Models and binaries" -ForegroundColor Cyan
if ($NoModels) {
    Write-Host "    skipped (-NoModels); fetching llama.cpp binaries only"
    & $Python -m meai.tools.fetch llama
} else {
    & $Python -m meai.tools.fetch all
    if ($WithVlm) { & $Python -m meai.tools.fetch vlm }
}
if ($LASTEXITCODE -ne 0) { throw "model download failed" }

Write-Host "`n[3/4] Test fixtures" -ForegroundColor Cyan
if ($NoFixtures) {
    Write-Host "    skipped (-NoFixtures)"
} else {
    & $Python -m meai.cli fixtures
}

Write-Host "`n[4/4] Checks" -ForegroundColor Cyan
& $Python -m meai.cli doctor

Write-Host @"

Setup complete.

    .\.venv\Scripts\meai.exe run data\fixtures\meeting_sv.wav --docs data\fixtures\documents
    .\.venv\Scripts\meai.exe chat

Speaker diarization additionally needs a HuggingFace token:
    `$env:HF_TOKEN = "hf_..."
and accepted conditions on pyannote/speaker-diarization-3.1 and
pyannote/segmentation-3.0.
"@ -ForegroundColor Green
