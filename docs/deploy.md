# Deploying Ankahi

The backend runs on the desktop (GPU) and is reached through a Cloudflare Tunnel. The frontend is a
static Vite build on Vercel at `https://ankahi.dhruvtoocool.in`. Steps 2-3 need your Cloudflare and
Vercel accounts; nothing here has been run on your accounts yet.

Suggested hostnames:
- frontend: `ankahi.dhruvtoocool.in` (Vercel)
- backend: `api.ankahi.dhruvtoocool.in` (Cloudflare Tunnel -> `localhost:8000`)

Both the tunnel route and the CNAME have to live in the DNS zone for `dhruvtoocool.in`. If that zone is
on Cloudflare (needed for `cloudflared tunnel route dns`), add the Vercel CNAME there too.

## Current live setup (29 Nov 2026)

- **Frontend**: Vercel project `ankahi` (account dhruv-mat), production at **https://ankahi.dhruvtoocool.in** (also ankahi-ruddy.vercel.app). The domain's nameservers are already Vercel's (ns1/ns2.vercel-dns.com), so Vercel serves the subdomain directly; no GoDaddy record needed. Vercel env: `SARVAM_API_KEY`, `ANKAHI_API_TOKEN` (secrets), `VITE_API_BASE` = desktop tunnel URL. Cloud fallback functions live in `web/api/fallback/`.
- **Backend**: the desktop via a Cloudflare *quick* tunnel (`scripts/serve_remote.ps1`). A Cloudflare *named* tunnel on `api.ankahi.dhruvtoocool.in` needs the zone's DNS on Cloudflare, which it isn't (DNS is at Vercel), so it's not used. If the quick-tunnel URL changes, run `scripts/set_backend_url.ps1` (updates `VITE_API_BASE` and redeploys).
- **CORS**: `.env` `ANKAHI_ALLOWED_ORIGINS` includes https://ankahi.dhruvtoocool.in and https://ankahi-ruddy.vercel.app.
- The tunnel URL is in the public JS bundle (not in git, not rendered in the UI); the backend is PIN-protected with a lockout.

## Before the repo goes public or the demo is recorded

1. **Change the PIN / API token** (currently a short PIN, protected by a 10-tries lockout): put a new value in `.env` (`py -c "import secrets; print(secrets.token_urlsafe(24))"` → `ANKAHI_API_TOKEN=`), then restart the backend (`scripts\serve_remote.ps1 -Stop`, then start it again). The old token stops working immediately.
2. **Restart the tunnel** so any URL seen so far is dead (a quick tunnel gets a new random URL on every start).
3. **Scan**: `py -3.11 -m uv run python scripts/check_public.py --history` must print `clean` (it checks tracked files + all history for .env secret values, tunnel URLs and key-like strings).
4. **UI**: the page never renders the token (password field) or backend URLs. Don't show the browser address bar or `.env` on screen while recording.

## 0. Security first: API token

Before starting the tunnel, set `ANKAHI_API_TOKEN` in `.env` (generate one with `py -c "import secrets; print(secrets.token_urlsafe(32))"`) and restart the backend. Every endpoint except `/api/v1/health` then requires `Authorization: Bearer <token>`. Without a token, the backend refuses any request that arrives through the tunnel (403), so nobody on the internet can make your cloned voice speak. Type the token into the "API token" field on the web page once; it is stored in that browser's localStorage and never shipped in the public bundle.

## 1. Backend on the desktop

```powershell
cd C:\Users\admin\Documents\GitHub\Ankahi
copy .env.example .env          # first time; fill in values
ollama serve                    # if not already running (OLLAMA_HOST in .env must match)
py -3.11 -m uv run uvicorn ankahi.api.main:app --host 127.0.0.1 --port 8000
```

- Check: `curl http://localhost:8000/api/v1/health` returns `{"mode":"local", ...}`. `warmup` changes
  from `running` to `ok` once Gemma is loaded (it runs in the background; startup does not wait).
- Bind to `127.0.0.1`: the tunnel connects locally, so the port never needs to be open on the LAN.
- `ffmpeg` must be on PATH (browser recordings are webm/opus). `/health` reports `"ffmpeg": true`.
- Models load lazily on the first request per language (the first utterance is slow: ~5-10 s).
- Per-request timings: `logs/api_timings.jsonl`. Interactive API docs: `http://localhost:8000/docs`.

Frontend dev server (optional, for local testing):

```powershell
cd web
copy .env.example .env.local
npm install
npm run dev                     # http://localhost:5173 (already in ANKAHI_ALLOWED_ORIGINS)
```

The microphone works on `localhost` and on HTTPS origins only.

## 2. Cloudflare Tunnel (backend -> api.ankahi.dhruvtoocool.in)

1. Install cloudflared: `winget install --id Cloudflare.cloudflared`
2. Log in (opens a browser; pick the `dhruvtoocool.in` zone): `cloudflared tunnel login`
   This writes `%USERPROFILE%\.cloudflared\cert.pem`.
3. Create the tunnel: `cloudflared tunnel create ankahi`
   Note the UUID; it writes `%USERPROFILE%\.cloudflared\<UUID>.json` (a secret: never commit it).
4. Route DNS: `cloudflared tunnel route dns ankahi api.ankahi.dhruvtoocool.in`
   (creates a proxied CNAME `api.ankahi` -> `<UUID>.cfargotunnel.com`).
5. Config: copy `deploy/cloudflared-config.example.yml` to `%USERPROFILE%\.cloudflared\config.yml`
   and fill in the UUID and your Windows user name. Ingress sends `api.ankahi.dhruvtoocool.in` to
   `http://localhost:8000` and everything else to 404.
6. Test in the foreground: `cloudflared tunnel run ankahi`, then
   `curl https://api.ankahi.dhruvtoocool.in/api/v1/health`.
7. Run as a Windows service (admin PowerShell):
   ```powershell
   cloudflared service install
   ```
   The service reads `config.yml` from the systemprofile directory; if it does not start, copy
   `config.yml` and `<UUID>.json` to `C:\Windows\System32\config\systemprofile\.cloudflared\`
   and fix `credentials-file` in the copied config. Manage it with `sc start cloudflared` /
   `sc stop cloudflared`.

The uvicorn server itself is not a service; start it (step 1) when you want the live demo up.

## 3. Vercel (frontend -> ankahi.dhruvtoocool.in)

1. vercel.com -> Add New Project -> import the GitHub repo.
2. Root directory: `web`. Framework preset: Vite (build `npm run build`, output `dist`).
3. Environment variables (Production and Preview):
   - `VITE_API_BASE=https://api.ankahi.dhruvtoocool.in`
   - `SARVAM_API_KEY` and `ANKAHI_API_TOKEN` (the same PIN as the desktop): server-side only, used by
     the serverless fallback in `web/api/fallback/*`. Never prefix them with `VITE_`.
   `VITE_*` values are baked in at build time: redeploy after changing them. They are public, so
   never put keys in them.
4. Deploy, then Project -> Settings -> Domains -> add `ankahi.dhruvtoocool.in`.
5. DNS: add `CNAME ankahi -> cname.vercel-dns.com` (use the exact target Vercel shows). If the zone
   is on Cloudflare, set this record to **DNS only** (grey cloud) so Vercel can issue the certificate.
6. Wait for Vercel to show the domain as valid, then open `https://ankahi.dhruvtoocool.in`.

CLI alternative: `cd web && npx vercel link && npx vercel env add VITE_API_BASE && npx vercel --prod`.

## 4. CORS

The backend only accepts browser requests from origins in `ANKAHI_ALLOWED_ORIGINS` (`.env`,
comma-separated, no trailing slashes):

```
ANKAHI_ALLOWED_ORIGINS=http://localhost:5173,https://ankahi.dhruvtoocool.in
```

Add a Vercel preview URL here if you test previews. Restart uvicorn after changing `.env`.

## 5. Fallback mode (desktop off / no GPU)

- Backend switch: `ANKAHI_MODE=fallback` in `.env` (default `local`). Per request, for testing:
  `?mode=fallback` or header `X-Ankahi-Mode: fallback`.
- Pipeline: Sarvam STT `saaras:v4` (top-1 only) -> correction with backend `sarvam` -> Sarvam TTS
  `bulbul:v3` with a stock speaker (`SARVAM_TTS_SPEAKER`, default `priya`). No voice cloning; the UI
  labels it "stock voice (not a clone)". `/voices` returns 409 in this mode.
- Without `SARVAM_API_KEY` every Sarvam call is a mock: STT returns `[mock] fallback transcript`,
  TTS returns a short tone, and responses carry `"mock": true` plus a `mocked` map. `/health` shows
  the same. Add the key to `.env` to use the real API (the clients follow docs.sarvam.ai as of
  27 Nov 2026 but have not been run against the live API).
- Frontend: on load it calls `/health` on `VITE_API_BASE`. If that fails it switches to the **cloud
  fallback**: Vercel serverless functions on the page's own origin (`web/api/fallback/`, Node 20, no
  torch): `POST /api/fallback/utterance` (multipart audio + lang -> Sarvam STT, one hypothesis, always
  needs confirmation, no LLM call), `POST /api/fallback/speak` (Sarvam TTS, stock voice, engine
  `sarvam_stock`, synthetic) and `GET /api/fallback/health`. Auth is `Authorization: Bearer <PIN>`
  against `ANKAHI_API_TOKEN` (constant-time compare). A per-IP failure counter (10 failures / 10 min
  -> 429) is kept in function memory: serverless instances do not share it, so it is best effort, not a
  hard lockout; use a long PIN. The UI labels this mode "Cloud fallback: stock voice, no cloning".
- **Privacy:** in the cloud fallback the audio and text go to Sarvam, whose terms (ToS section 17.5)
  allow it to train on inputs. The UI banner says so. Local mode keeps everything on the desktop.
- Tests: `cd web && npm test` (node:test, mocked fetch, no network).
