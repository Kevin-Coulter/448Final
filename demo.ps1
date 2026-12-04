param(
    [switch]$Offline,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$repoRoot = (Get-Location).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment not found at $python. Run: uv venv .venv; uv pip install --python .venv\Scripts\python.exe -e ."
}

# Make the editable source importable even when the package has not yet been installed.
$oldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($oldPythonPath) { "$repoRoot\src;$oldPythonPath" } else { "$repoRoot\src" }
$modeArgs = if ($Offline) { @("--offline") } else { @() }
$outputRoot = Join-Path $repoRoot "runs\ta-interactive"
New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
$stdoutLog = Join-Path $outputRoot "backend.stdout.log"
$stderrLog = Join-Path $outputRoot "backend.stderr.log"

Write-Host "Starting CMPSC 448 interactive demo..."
if ($Offline) {
    Write-Host "Mode: SCRIPTED REHEARSAL (no API calls; supports the clickable departure-delay example only)." -ForegroundColor Yellow
} else {
    Write-Host "Mode: LIVE (the TA's question will use the server-side Anthropic adapter and spending ledger)." -ForegroundColor Cyan
}
Write-Host "Run records: $outputRoot"
Write-Host "Backend diagnostics: $stdoutLog and $stderrLog"

$arguments = @("-u", "-m", "data_team.interactive_demo", "--repo-root", ('"' + $repoRoot + '"'), "--host", "127.0.0.1", "--port", "$Port", "--output-root", ('"' + $outputRoot + '"')) + $modeArgs
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repoRoot -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
$url = "http://127.0.0.1:$Port/"
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($process.HasExited) {
            throw "The demo backend exited before it was ready (exit code $($process.ExitCode))."
        }
        try {
            $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 250 }
    }
    if (-not $ready) { throw "The demo backend did not become ready at $url." }
    Write-Host "Demo ready: $url" -ForegroundColor Green
    Write-Host "Backend PID: $($process.Id). Press Ctrl+C here to stop the demo."
    Start-Process $url | Out-Null
    while (-not $process.HasExited) {
        Wait-Process -Id $process.Id -Timeout 2 -ErrorAction SilentlyContinue | Out-Null
    }
    if ($process.ExitCode -ne 0) { Write-Warning "The demo backend exited with code $($process.ExitCode)." }
} finally {
    if ($process -and -not $process.HasExited) {
        Write-Host "Stopping demo backend..."
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
    $env:PYTHONPATH = $oldPythonPath
}
