<#
.SYNOPSIS
Windows equivalent of `make run` and `make stop` (scripts/run.sh).

.DESCRIPTION
Start:  scripts\run.cmd   (PowerShell or Command Prompt, from the repository root)
Stop:   scripts\stop.cmd
Needs only Docker Desktop. With GOOGLE_CLOUD_PROJECT set, it also needs the Google Cloud CLI
(gcloud auth login) and keeps a short-lived Vertex AI token fresh in the background.
#>
param(
    [switch]$Stop,
    [string]$Refresh
)

# Native tools (docker, gcloud) write progress to stderr; check exit codes instead of stopping on it.
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$Runtime = Join-Path $Root 'runtime'
$PidFile = Join-Path $Runtime 'cloud-auth.pid'

function Write-Token([string]$Folder) {
    $token = ''
    try { $token = ((& gcloud auth print-access-token --quiet 2>$null) | Out-String).Trim() } catch { }
    if (-not $token) {
        Write-Host 'Google authorization failed. Check gcloud auth login.'
        return $false
    }
    $temporary = Join-Path $Folder ('token.' + [guid]::NewGuid().ToString('N'))
    [IO.File]::WriteAllText($temporary, $token)
    Move-Item -Force $temporary (Join-Path $Folder 'token')
    Write-Host 'Stepwise runtime Google authorization refreshed.'
    return $true
}

function Get-Refresher {
    if (-not (Test-Path $PidFile)) { return $null }
    $id = 0
    if (-not [int]::TryParse((Get-Content $PidFile -Raw).Trim(), [ref]$id)) { return $null }
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue
    if ($process -and $process.CommandLine -like '*run.ps1*-Refresh*') { return $id }
    return $null
}

function Get-ComposeConfig {
    $json = (& docker compose config --format json) | Out-String
    if ($LASTEXITCODE -ne 0) { return $null }
    return $json | ConvertFrom-Json
}

function Get-AuthDir($Config) {
    if ($Config) {
        $mount = $Config.services.api.volumes | Where-Object { $_.target -eq '/run/stepwise-auth' }
        if ($mount) { return $mount.source }
    }
    return Join-Path $Runtime 'auth'
}

# Background token refresher, started by the launcher below. Tokens last about an hour.
if ($Refresh) {
    while ($true) {
        Start-Sleep -Seconds 1200
        [void](Write-Token $Refresh)
    }
}

Set-Location $Root
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host 'Docker was not found. Install Docker Desktop and start it, then run scripts\run.cmd again.'
    exit 1
}

if ($Stop) {
    $authDir = Get-AuthDir (Get-ComposeConfig)
    & docker compose down
    $code = $LASTEXITCODE
    if ($id = Get-Refresher) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    Remove-Item -Force -ErrorAction SilentlyContinue $PidFile, (Join-Path $authDir 'token')
    exit $code
}

foreach ($name in 'artifacts', 'data', 'model-cache', 'qdrant') {
    New-Item -ItemType Directory -Force (Join-Path $Runtime $name) | Out-Null
}
& docker info --format '{{.ServerVersion}}' *> $null
$config = if ($LASTEXITCODE -eq 0) { Get-ComposeConfig } else { $null }
if (-not $config) {
    Write-Host 'Docker is not responding. Start Docker Desktop, wait for "Engine running", then try again.'
    exit 1
}
$project = $config.services.api.environment.GOOGLE_CLOUD_PROJECT
$authDir = Get-AuthDir $config
New-Item -ItemType Directory -Force $authDir | Out-Null
if ($project) {
    if (-not (Write-Token $authDir)) { exit 1 }
    if (-not (Get-Refresher)) {
        $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Refresh', "`"$authDir`"")
        $process = Start-Process powershell.exe -WindowStyle Hidden -PassThru -ArgumentList $arguments
        Set-Content -Path $PidFile -Value $process.Id
    }
} else {
    Write-Host 'Set GOOGLE_CLOUD_PROJECT and sign in with gcloud to enable Gemini feedback and reference essays.'
}

# The pipeline jobs are expected to exit successfully. The web dependency chain
# gates startup on those jobs and API readiness, so wait for web health.
& docker compose up --build -d --wait --wait-timeout 1800 web
if ($LASTEXITCODE -ne 0) {
    & docker compose ps -a
    Write-Host 'Startup failed. Run docker compose logs api.'
    exit 1
}
$webPort = if ($env:STEPWISE_WEB_PORT) { $env:STEPWISE_WEB_PORT } else { '8080' }
$apiPort = if ($env:STEPWISE_API_PORT) { $env:STEPWISE_API_PORT } else { '8000' }
Write-Host "Stepwise is ready: http://localhost:$webPort | API: http://localhost:$apiPort/docs"
