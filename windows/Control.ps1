param([ValidateSet("cse8","cse17","wsl")][string]$Target="cse8",[switch]$ServiceOnly)
$ErrorActionPreference="Stop"
$python=Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\pythonw.exe"
if (!(Test-Path -LiteralPath $python)) { $python=(Get-Command pythonw.exe -ErrorAction Stop).Source }
$entry=Join-Path $PSScriptRoot 'control.py'
$base='http://localhost:18990/'
function Test-VapControl {
    try {
        $check=Invoke-WebRequest $base -UseBasicParsing -TimeoutSec 2
        return $check.StatusCode -eq 200 -and $check.Content.Contains('X-Vap-Control')
    } catch {return $false}
}
if (!(Test-VapControl)) {
    $app=Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList '-I', ('"'+$entry+'"') -WorkingDirectory $PSScriptRoot -PassThru
    for($i=0;$i -lt 30;$i++){
        Start-Sleep -Milliseconds 300
        if($app.HasExited){throw "Control service failed to start."}
        if(Test-VapControl){break}
    }
    if(!(Test-VapControl)){throw "Check Windows loopback port 18990."}
}
if(!$ServiceOnly){Start-Process -FilePath ($base+'?target='+$Target)}
