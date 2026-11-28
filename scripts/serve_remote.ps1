# Start the Ankahi backend + a Cloudflare quick tunnel as detached processes
# (they keep running if the terminal or Claude session closes) and print the HTTPS URL.
#
#   powershell -ExecutionPolicy Bypass -File scripts\serve_remote.ps1          # start
#   powershell -ExecutionPolicy Bypass -File scripts\serve_remote.ps1 -Stop    # stop both
#
# Requires ANKAHI_API_TOKEN in .env: without it, tunnel requests are refused (403).
param([switch]$Stop, [int]$Port = 8000)

$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root "logs"
$pidFile = Join-Path $logs "serve_remote.pids"
$cloudflared = if (Get-Command cloudflared -ErrorAction SilentlyContinue) { "cloudflared" } else { "$env:USERPROFILE\tools\cloudflared.exe" }

if ($Stop) {
    if (Test-Path $pidFile) {
        Get-Content $pidFile | ForEach-Object { try { Stop-Process -Id ([int]$_) -Force -ErrorAction Stop } catch {} }
        Remove-Item $pidFile
    }
    Write-Output "stopped"
    exit 0
}

if (-not (Select-String -Path (Join-Path $root ".env") -Pattern '^ANKAHI_API_TOKEN=.+' -Quiet)) {
    Write-Error "Set ANKAHI_API_TOKEN in .env first"; exit 1
}

$apiLog = Join-Path $logs "serve_api.log"
$tunLog = Join-Path $logs "serve_tunnel.log"
Remove-Item $apiLog, "$apiLog.err", $tunLog, "$tunLog.err" -ErrorAction SilentlyContinue

$api = Start-Process -FilePath "py" -ArgumentList "-3.11", "-m", "uv", "run", "uvicorn", "ankahi.api.main:app", "--host", "127.0.0.1", "--port", "$Port" `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $apiLog -RedirectStandardError "$apiLog.err"
$tun = Start-Process -FilePath $cloudflared -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port" `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $tunLog -RedirectStandardError "$tunLog.err"
@($api.Id, $tun.Id) | Set-Content $pidFile

$url = $null
for ($i = 0; $i -lt 60 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    $m = Select-String -Path "$tunLog.err", $tunLog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { $url = $m.Matches[0].Value }
}
if ($url) { Write-Output "TUNNEL_URL=$url"; Write-Output "Record page: $url/record" }
else { Write-Output "Tunnel URL not found yet; check $tunLog.err" }
