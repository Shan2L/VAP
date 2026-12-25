param([int]$Port = 18991, [string]$Bind = '127.0.0.1', [switch]$Stop, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
# The installation directory holds env\ (Python with VAP installed) next to this script.
$python = Join-Path $PSScriptRoot 'env\Scripts\pythonw.exe'
$data = Join-Path $env:LOCALAPPDATA 'VAP'
$log = Join-Path $data 'server.log'
$url = "http://localhost:$Port/"
function Get-Listener { Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1 }
if ($Stop) {
    $listener = Get-Listener
    if ($listener) { Stop-Process -Id $listener.OwningProcess }
    exit 0
}
if (!(Get-Listener)) {
    New-Item -ItemType Directory -Force $data | Out-Null
    $env:VAP_HOME = $data
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    Start-Process -WindowStyle Hidden -FilePath $python -WorkingDirectory $data -ArgumentList '-m', 'vap.cli', 'start', '--host', $Bind, '--port', $Port -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    for ($i = 0; $i -lt 80 -and !(Get-Listener); $i++) { Start-Sleep -Milliseconds 250 }
    if (!(Get-Listener)) { throw "VAP did not start. See $log.err" }
}
if (!$NoBrowser) { Start-Process $url }
