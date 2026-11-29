# Point the Vercel frontend (ankahi.dhruvtoocool.in) at the desktop backend's current tunnel URL,
# then redeploy. Run after the quick tunnel restarts with a new trycloudflare.com address.
#
#   powershell -ExecutionPolicy Bypass -File scripts\set_backend_url.ps1            # reads logs\serve_tunnel.log.err
#   powershell -ExecutionPolicy Bypass -File scripts\set_backend_url.ps1 -Url https://YOUR-TUNNEL.trycloudflare.com
param([string]$Url = "")

$root = Split-Path -Parent $PSScriptRoot
if (-not $Url) {
    $m = Select-String -Path (Join-Path $root "logs\serve_tunnel.log.err") -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if (-not $m) { Write-Error "No tunnel URL found; pass -Url"; exit 1 }
    $Url = $m.Matches[0].Value
}
Push-Location (Join-Path $root "web")
try {
    $Url | npx --yes vercel@latest env add VITE_API_BASE production --force | Out-Null
    npx --yes vercel@latest deploy --prod --yes | Select-String -Pattern "Production URL|ready" | Select-Object -Last 1
    Write-Output "Frontend now points at the backend tunnel (not printed)."
} finally { Pop-Location }
