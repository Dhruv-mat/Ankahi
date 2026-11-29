# Start the Auto-AVSR worker in WSL (Ubuntu-22.04), detached, on 127.0.0.1:8020.
#   powershell -File scripts/avsr_worker.ps1          # start (no-op if already up)
#   powershell -File scripts/avsr_worker.ps1 -Stop
# Needs ~1-2 GB VRAM. Log: logs/avsr_worker.log
param([switch]$Stop, [int]$Port = 8020, [string]$Distro = "Ubuntu-22.04")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repo.Substring(0, 1).ToLower()
$wslRepo = "/mnt/$drive" + ($repo.Substring(2) -replace "\\", "/")

if ($Stop) {
    wsl -d $Distro -u root -- bash -lc "pkill -f 'uvicorn worker:app' || true"
    Write-Host "AVSR worker stopped"; exit 0
}
try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2; if ($h.ok) { Write-Host "AVSR worker already up ($($h.device))"; exit 0 } } catch {}

New-Item -ItemType Directory -Force (Join-Path $repo "logs") | Out-Null
$cmd = "source ~/avsr/venv/bin/activate && cd $wslRepo/ankahi/visual/wsl && exec python -m uvicorn worker:app --host 127.0.0.1 --port $Port > $wslRepo/logs/avsr_worker.log 2>&1"
Start-Process -WindowStyle Hidden -FilePath "wsl.exe" -ArgumentList @("-d", $Distro, "-u", "root", "--", "bash", "-lc", "`"$cmd`"")

Write-Host "Starting AVSR worker; waiting for the model to load..."
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2; if ($h.ok) { Write-Host "AVSR worker up on :$Port ($($h.device), $($h.ckpt))"; exit 0 } } catch {}
}
Write-Error "AVSR worker did not come up in 2 min; see logs/avsr_worker.log"
