# LocalKVFlash Windows 10/11 Desktop App Launcher (Native Edge/Chrome App Window)
param(
    [int]$Port = 8100,
    [string]$Model = ""
)

$ErrorActionPreference = "Stop"
$VenvDir = Join-Path $env:USERPROFILE ".localkvflash\venv"
$PyExe = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $PyExe)) {
    Write-Host "[LocalKVFlash] Bootstrapping isolated Python runtime in $VenvDir ..."
    New-Item -ItemType Directory -Force -Path (Split-Path $VenvDir) | Out-Null
    $CpuWhlIdx = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
    $GhWhl = "https://github.com/jfson/LocalKVFlash/releases/download/v0.3.2/localkvflash-0.3.2-py3-none-any.whl"
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv $VenvDir --python 3.12
        & uv pip install --python $PyExe --extra-index-url $CpuWhlIdx "localkvflash[llama-cpp] @ $GhWhl"
        if ($LASTEXITCODE -ne 0) { & uv pip install --python $PyExe $GhWhl }
    } else {
        & python -m venv $VenvDir
        & $PyExe -m pip install --upgrade --prefer-binary --extra-index-url $CpuWhlIdx "localkvflash[llama-cpp] @ $GhWhl"
        if ($LASTEXITCODE -ne 0) { & $PyExe -m pip install --upgrade $GhWhl }
    }
}

$HealthUrl = "http://127.0.0.1:$Port/health"
$Running = $false
try {
    $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 1 -UseBasicParsing
    if ($resp.StatusCode -eq 200) { $Running = $true }
} catch {}

if (-not $Running) {
    $ArgsList = @("-m", "localkvflash.cli", "run", "--async-load", "--draft-model", "auto", "--host", "127.0.0.1", "--port", "$Port")
    if ($Model -ne "") { $ArgsList = @("-m", "localkvflash.cli", "run", $Model) + $ArgsList[3..($ArgsList.Length-1)] }
    Start-Process -FilePath $PyExe -ArgumentList $ArgsList -WindowStyle Hidden
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 250
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 1 -UseBasicParsing
            if ($resp.StatusCode -eq 200) { break }
        } catch {}
    }
}

$AppUrl = "http://127.0.0.1:$Port/"
$Browsers = @(
    "$env:ProgramFiles(x86)\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"
)
$Opened = $false
foreach ($b in $Browsers) {
    if (Test-Path $b) {
        Start-Process -FilePath $b -ArgumentList "--app=$AppUrl", "--window-size=1040,760"
        $Opened = $true
        break
    }
}
if (-not $Opened) { Start-Process $AppUrl }
