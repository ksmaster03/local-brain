# local-brain incremental sync (run by Task Scheduler "LocalBrainSync").
# Ingests only changed files; appends output to logs\sync.log (kept to the last ~2000 lines).
# ASCII only on purpose: Windows PowerShell 5.1 misreads non-BOM UTF-8 .ps1 files.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir 'sync.log'
$env:PYTHONUTF8 = '1'

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\uv.exe' }

$stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
Add-Content -Path $log -Encoding UTF8 -Value "=== $stamp sync start"
# 'python -m' instead of .venv\Scripts\local-brain.exe: Smart App Control blocks venv launchers
$out = & $uv run --directory $root python -m local_brain.cli ingest 2>&1 | ForEach-Object { "$_" }
$code = $LASTEXITCODE
Add-Content -Path $log -Encoding UTF8 -Value $out
Add-Content -Path $log -Encoding UTF8 -Value "=== exit $code"

$lines = Get-Content -Path $log -Encoding UTF8
if ($lines.Count -gt 2000) { $lines[-2000..-1] | Set-Content -Path $log -Encoding UTF8 }
exit $code
