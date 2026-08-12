<#
.SYNOPSIS
    Reclaim disk space. Nothing outside this folder is ever touched.

.DESCRIPTION
    Tiers, smallest first:

      (default)  data/work, data/logs, data/cache      pipeline output
      -Cache     + vendor/uv-cache                     wheel download cache (GBs)
      -Models    + models/, vendor/llama.cpp           model weights (GBs)
      -All       + .venv, vendor/python, fixtures      everything reproducible

    -All leaves only the source tree. scripts/setup.ps1 rebuilds the rest.
    To reclaim everything at once, just delete the whole folder — that is the
    point of keeping it self-contained.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/clean.ps1 -Cache

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/clean.ps1 -All -Force
#>
[CmdletBinding()]
param(
    [switch]$Cache,
    [switch]$Models,
    [switch]$All,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$targets = @("data\work", "data\logs", "data\cache", "data\index")
if ($Cache -or $All) { $targets += "vendor\uv-cache" }
if ($Models -or $All) { $targets += @("models", "vendor\llama.cpp", "vendor\piper-voices") }
if ($All) { $targets += @(".venv", "vendor\python", "data\fixtures", ".pytest_cache") }

$existing = $targets | Where-Object { Test-Path (Join-Path $Root $_) }
if (-not $existing) {
    Write-Host "Nothing to clean." -ForegroundColor Green
    exit 0
}

Write-Host "Will delete:" -ForegroundColor Cyan
$total = 0
foreach ($target in $existing) {
    $path = Join-Path $Root $target
    $size = (Get-ChildItem $path -Recurse -File -ErrorAction SilentlyContinue |
             Measure-Object -Property Length -Sum).Sum
    if (-not $size) { $size = 0 }
    $total += $size
    Write-Host ("  {0,-24} {1,8:N2} GB" -f $target, ($size / 1GB))
}
Write-Host ("  {0,-24} {1,8:N2} GB" -f "TOTAL", ($total / 1GB)) -ForegroundColor Yellow

if (-not $Force) {
    $reply = Read-Host "`nProceed? [y/N]"
    if ($reply -ne "y") {
        Write-Host "Nothing deleted."
        exit 1
    }
}

foreach ($target in $existing) {
    Remove-Item (Join-Path $Root $target) -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "  removed $target"
}

Get-ChildItem $Root -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ("`nReclaimed {0:N2} GB" -f ($total / 1GB)) -ForegroundColor Green
if ($All) { Write-Host "Rebuild with: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1" }
