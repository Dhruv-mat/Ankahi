# Official MCP servers: Vercel, Cloudflare, Supabase (checked 28 Nov 2026)

Decision it feeds: which MCP servers to add to Claude Code for M4 (Vercel frontend at ankahi.dhruvtoocool.in, Cloudflare Tunnel for backend).

## Claude Code syntax (https://code.claude.com/docs/en/mcp)
- `claude mcp add --transport http <name> <url> [--scope local|project|user] [--header "Authorization: Bearer <token>"]` (`-t`, `-H`, `-s` short forms). Default scope is local. Project scope writes `.mcp.json` (committed; never put a token in it, use env expansion or local/user scope).
- OAuth: `/mcp` in session, or `claude mcp login <name>`. For a machine with no browser/display, `claude mcp login <name> --no-browser` prints the auth URL; open it on another machine (the MacBook), then paste the full redirect URL back (use `ssh -t` so the paste works). `--callback-port` pins the callback port.
- Caveat: if `headers.Authorization` is set and the server rejects it, Claude Code does not fall back to OAuth.
- `claude -p`/Agent SDK cannot run OAuth; authenticate interactively first.

## 1. Vercel (official, first-party)
- Source: https://vercel.com/docs/agent-resources/vercel-mcp (updated 2026-09-15)
- URL: `https://mcp.vercel.com` (remote, Streamable HTTP).
- Auth: OAuth only (browser, per-team grant). Docs describe no API-token/header option. Only reviewed/CIMD clients are accepted; Claude Code is listed as supported. Headless alternative: the `--no-browser` URL-paste flow above, or use the Vercel CLI with `VERCEL_TOKEN` (separate auth from MCP).
- Add: `claude mcp add --transport http vercel --scope user https://mcp.vercel.com` then `claude mcp login vercel --no-browser`.
- Tools that matter (https://vercel.com/docs/agent-resources/vercel-mcp/tools):
  - Deploy: `create_deployment` (git source or files), `deploy_to_vercel` (inline files only, max 300 files / 3 MiB each / 4 MiB total; cannot read local paths; docs say prefer the Vercel CLI for local projects), `create_git_project`, `cancel_deployment`, `upload_file`. Best route for us: push to GitHub, link the repo (git source), or use `vercel` CLI.
  - Env vars: `create_project_env`, `edit_project_env`, `filter_project_envs`, `get_project_env`.
  - Domains/DNS: `create_or_transfer_domain`, `get_domain`, `get_domain_config`, `create_record`, `update_record`, `get_records`. Adding a domain to a specific project: could not confirm the exact tool name (likely in the Projects category, not read). Note: `dhruvtoocool.in` DNS is likely elsewhere, so a CNAME to Vercel must be added at that DNS host.
  - Logs: `get_deployment_build_logs`, `list_deployment_events`, `get_runtime_logs`, `get_runtime_errors`, `get_deployment`, `list_deployments`.
- Verdict: ADOPT (OAuth requires one-time remote-login dance).

## 2. Cloudflare (official, github.com/cloudflare/mcp-server-cloudflare and github.com/cloudflare/mcp)
- Sources: https://github.com/cloudflare/mcp-server-cloudflare , https://github.com/cloudflare/mcp
- Current remote servers (all Streamable HTTP at `/mcp`; old `/sse` returns 410):
  - Cloudflare API (recommended): `https://mcp.cloudflare.com/mcp`
  - Documentation: `https://docs.mcp.cloudflare.com/mcp`
  - Container: `https://containers.mcp.cloudflare.com/mcp`
  - Browser Run: `https://browser.mcp.cloudflare.com/mcp`
  - DEX: `https://dex.mcp.cloudflare.com/mcp`
  - CASB: `https://casb.mcp.cloudflare.com/mcp`
  - Blog: `https://blog.mcp.cloudflare.com/mcp`
  - Demo Day: `https://demo-day.mcp.cloudflare.com/mcp`
  - Deprecated (migrate to API server): AI Gateway, Audit Logs, AutoRAG, DNS Analytics, GraphQL, Logpush, Observability, Radar, Workers Bindings, Workers Builds.
- Tunnels/DNS coverage: NO dedicated server covers Tunnels. The only DNS-specific one (DNS Analytics) is deprecated and analytics-only. The Cloudflare API "code mode" server (`mcp.cloudflare.com/mcp`, tools: `docs`, `search`, `execute`, `whoami`; `?codemode=false` gives one tool per endpoint) wraps the whole REST API via `cloudflare.request()`. README lists DNS (example adds an A record) as supported; it does not mention Tunnels, so cfd_tunnel endpoints are unverified (could be reachable via `search` over the OpenAPI spec if token has Tunnel scope). Treat as unverified; default plan: `cloudflared` CLI for tunnels.
- Auth: OAuth (recommended; scopes chosen at consent) or Bearer API token (user or account token; account tokens need "Account Resources: Read"; tokens with client-IP filtering unsupported). Token scopes needed for us: Zone > DNS > Edit, Account > Cloudflare Tunnel > Edit (if tunnels reachable).
- Add (headless): `claude mcp add --transport http cloudflare-api --scope user https://mcp.cloudflare.com/mcp --header "Authorization: Bearer $CF_API_TOKEN"`. OAuth alternative: omit header, then `claude mcp login cloudflare-api --no-browser`.
- Verdict: ADAPT (useful for DNS; tunnels via `cloudflared` CLI).

## 3. Supabase (official; recorded only, not recommended)
- Source: https://supabase.com/docs/guides/getting-started/mcp
- URL: `https://mcp.supabase.com/mcp` (remote HTTP; local CLI dev: `http://localhost:54321/mcp`). Query params: `?project_ref=<id>` (single project, disables account tools), `?read_only=true`.
- Auth: browser OAuth by default; for CI/headless use a personal access token as `Authorization: Bearer`.
- Add: `claude mcp add --scope project --transport http supabase "https://mcp.supabase.com/mcp"` then `/mcp` -> Authenticate.

## Not verified
- Exact Vercel tool for attaching a domain to a project; Cloudflare API server Tunnel reachability and token-scope names; licences of the server repos (not checked, hosted services).
