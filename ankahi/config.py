"""Settings from environment / .env. Never hard-code secrets."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
MODELS = ROOT / "models"
DEVICE = os.getenv("ANKAHI_DEVICE", "cuda")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
ALLOWED_ORIGINS = [o for o in os.getenv("ANKAHI_ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o]
# Optional cloud corrector (OpenAI Chat Completions). Empty key disables it; empty model = auto default.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "")


# Per-language corrector settings. CORRECTOR_BACKEND_<LANG> (HI/EN/TA) overrides CORRECTOR_BACKEND, default "ollama" (local Gemma).
# CORRECTOR_PROMPT_<LANG> likewise selects the prompt version (default "v2"; "v2h" = Hinglish-aware Hindi prompt).
# NOTE: backend "sarvam" sends the transcript TEXT to Sarvam's servers (their terms allow training on inputs).
def corrector_backend(lang: str) -> str:
    return (os.getenv(f"CORRECTOR_BACKEND_{lang.upper()}") or os.getenv("CORRECTOR_BACKEND") or "ollama").strip().lower()


def corrector_prompt(lang: str) -> str:
    return (os.getenv(f"CORRECTOR_PROMPT_{lang.upper()}") or os.getenv("CORRECTOR_PROMPT") or "v2").strip()
