"""Pre-publication check: fail if anything secret-like is tracked by git.

    py -3.11 -m uv run python scripts/check_public.py            # scan tracked files
    py -3.11 -m uv run python scripts/check_public.py --history  # also scan unpushed + all history

Flags: the current values of secret variables in .env, Cloudflare quick-tunnel URLs,
and common key formats (HF, OpenAI/Anthropic-style, Sarvam-like long hex/base64 tokens
assigned to KEY/TOKEN/SECRET names). Exit code 1 if anything is found.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET_VARS = ("ANKAHI_API_TOKEN", "SARVAM_API_KEY", "HF_TOKEN", "CF_API_TOKEN", "VERCEL_TOKEN")
PATTERNS = {
    "quick-tunnel URL": re.compile(r"[a-z0-9-]+\.trycloudflare\.com"),
    "HF token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "sk- key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "assigned secret": re.compile(r"(?i)(api[_-]?key|token|secret)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{24,}"),
}


def env_secrets() -> dict[str, str]:
    env = ROOT / ".env"
    out = {}
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in SECRET_VARS and len(v.strip()) >= 8:
                out[k.strip()] = v.strip()
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def scan(text: str, where: str, secrets: dict[str, str]) -> list[str]:
    hits = [f"{where}: value of {k}" for k, v in secrets.items() if v in text]
    for name, rx in PATTERNS.items():
        for m in rx.finditer(text):
            line = text[: m.start()].count("\n") + 1
            hits.append(f"{where}:{line}: {name}")
    return hits


def main() -> int:
    secrets = env_secrets()
    hits = []
    for rel in git("ls-files").splitlines():
        p = ROOT / rel
        if rel.endswith(("check_public.py", "uv.lock", "package-lock.json")) or not p.is_file():
            continue
        try:
            hits += scan(p.read_text(encoding="utf-8"), rel, secrets)
        except UnicodeDecodeError:
            continue  # binary
    if "--history" in sys.argv:
        log = git("log", "--all", "-p", "--no-color", "--", ".", ":(exclude)scripts/check_public.py",
                  ":(exclude)uv.lock", ":(exclude)web/package-lock.json")
        hits += [h.replace("history:", "history (git log -p):") for h in scan(log, "history", secrets)]
    # Patterns inside regexes / docs that describe the pattern itself are fine.
    hits = [h for h in hits if not h.startswith(("scripts/serve_remote.ps1", "docs/deploy.md"))]
    for h in hits:
        print("FOUND", h)
    print("clean" if not hits else f"{len(hits)} finding(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
