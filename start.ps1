$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = "C:\PythonEnvs\ai-common\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe"
    exit 1
}

Write-Host "Starting VoiceClone Studio on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Set-Location $ProjectDir
& $PythonExe -m uvicorn app:app --host 127.0.0.1 --port 8000
