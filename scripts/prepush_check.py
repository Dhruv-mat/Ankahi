"""Gate every push: secrets, tunnel URLs, voice recordings and model weights must never leave the machine.

    py -3.11 -m uv run python scripts/prepush_check.py            # checks origin/main..HEAD
    py -3.11 -m uv run python scripts/prepush_check.py && git push origin main

Fails (exit 1) on any of:
  1. gitleaks findings in the commits being pushed (gitleaks.exe on PATH or ~/tools),
  2. scripts/check_public.py --history findings (.env secret values, tunnel URLs, key patterns),
  3. forbidden paths in the commits being pushed or in the tracked tree: .env, anything under data/,
     voice references, audio/video files, model weights/adapters.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANGE = sys.argv[1] if len(sys.argv) > 1 else "origin/main..HEAD"
FORBIDDEN = re.compile(
    r"(^|/)\.env$|^data/|(^|/)voice_ref/|\.(wav|webm|mp4|m4a|flac|ogg|mp3)$|"
    r"\.(safetensors|pt|pth|bin|ckpt|onnx|gguf)$|(^|/)adapters?/|^models/"
)
ALLOWED = re.compile(r"^docs/.*\.wav$")  # none expected; keeps the pattern explicit


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main() -> int:
    problems: list[str] = []

    gl = shutil.which("gitleaks") or str(Path.home() / "tools" / "gitleaks.exe")
    if not Path(gl).exists() and not shutil.which("gitleaks"):
        problems.append("gitleaks not found (install it before pushing)")
    else:
        r = run([gl, "git", "--no-banner", "--redact", "--config", str(ROOT / ".gitleaks.toml"), f"--log-opts={RANGE}", "--exit-code", "1"])
        if r.returncode != 0:
            problems.append("gitleaks findings:\n" + (r.stdout + r.stderr)[-2000:])

    r = run([sys.executable, "scripts/check_public.py", "--history"])
    if r.returncode != 0:
        problems.append("check_public.py findings:\n" + r.stdout[-2000:])

    touched = set(run(["git", "log", "--name-only", "--format=", RANGE]).stdout.split())
    tracked = set(run(["git", "ls-files"]).stdout.split())
    bad = sorted(p for p in touched | tracked if FORBIDDEN.search(p) and not ALLOWED.search(p))
    if bad:
        problems.append("forbidden paths (recordings/voices/weights/.env/data):\n  " + "\n  ".join(bad[:50]))

    n = run(["git", "rev-list", "--count", RANGE]).stdout.strip()
    if problems:
        print(f"PUSH BLOCKED ({n} commits in {RANGE}):")
        for p in problems:
            print("-", p)
        return 1
    print(f"OK to push: {n} commits in {RANGE}; gitleaks clean, check_public clean, no recordings/voices/weights/.env")
    return 0


if __name__ == "__main__":
    sys.exit(main())
