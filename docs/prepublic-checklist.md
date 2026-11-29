# Pre-public checklist (for the user, 30 Nov)

Prepared overnight; **nothing here has been done yet** (PIN not rotated, repo still private). Run from the main checkout
(`C:\Users\admin\Documents\GitHub\Ankahi`) in PowerShell. Never paste the PIN or the tunnel URL into chat, docs or commits.

## Already verified (30 Nov, 02:30)
- [x] `scripts/check_public.py --history`: **clean** (tracked files + full history: .env values, tunnel URLs, key-like strings).
- [x] gitleaks over the full history (147 commits, `.gitleaks.toml`): **no leaks found**.
- [x] Pre-push gate on every push: gitleaks + check_public + forbidden paths (recordings, voices, adapters, weights, .env).
- [x] `.env` is gitignored; `.env.example` has placeholders only; Docker starts with no `.env` and no keys (fallback mode, "Key not set" banner).

## 1. Rotate the PIN (about 3 min)
1. New PIN: `py -c "import secrets; print(secrets.token_urlsafe(9))"` (or pick a new short PIN). Put it in `.env` as `ANKAHI_API_TOKEN=...`.
2. Vercel fallback uses the same token: `cd web; npx vercel@latest env rm ANKAHI_API_TOKEN production --yes; npx vercel@latest env add ANKAHI_API_TOKEN production` (paste the new PIN), then `npx vercel@latest deploy --prod --yes`.
3. Restart the backend only (keeps the tunnel URL):
   `Get-NetTCPConnection -LocalPort 8000 -State Listen | % { Stop-Process -Id $_.OwningProcess -Force }; Start-Process py -ArgumentList '-3.11','-m','uv','run','uvicorn','ankahi.api.main:app','--host','127.0.0.1','--port','8000' -WindowStyle Hidden -RedirectStandardOutput logs\serve_api.log -RedirectStandardError logs\serve_api.log.err`
4. On each device: Settings → PIN → enter the new PIN. Check https://ankahi.dhruvtoocool.in talks to the desktop (mode chip "Local").

## 2. Optional: new tunnel URL
The old quick-tunnel URL is inside the already-public JS bundle (never in git). For a fresh URL:
`powershell -ExecutionPolicy Bypass -File scripts\serve_remote.ps1 -Stop`, then `scripts\serve_remote.ps1`, then
`scripts\set_backend_url.ps1` (updates Vercel `VITE_API_BASE` and redeploys).

## 3. Final scans (1 min)
- `py -3.11 -m uv run python scripts/check_public.py --history` → must print `clean`
- `~\tools\gitleaks.exe git --no-banner --redact --config .gitleaks.toml --exit-code 1` → "no leaks found"

## 4. Licences the judges will read (already in README "Licences")
MIT for our code. Model/data licences: XTTS v2 = Coqui CPML (non-commercial), Auto-AVSR weights = research-only,
TORGO = academic use only (cite Rudzicz et al. 2012), Vaani = CC-BY-4.0 (attribution), IndicWhisper = MIT, Gemma = Gemma terms.

## 5. Make it public
`gh repo edit Dhruv-mat/Ankahi --visibility public --accept-visibility-change-consequences`
Then from any machine: `git clone https://github.com/Dhruv-mat/Ankahi && cd Ankahi && docker compose up --build` →
http://localhost:3000 shows the app.

## 6. Clean-up after the overnight run
- Remove the auto-resume job: `powershell -ExecutionPolicy Bypass -File scripts\resume_overnight.ps1 -Uninstall`
- Optional: `git worktree remove ..\Ankahi-overnight` once branch `overnight` is merged.
