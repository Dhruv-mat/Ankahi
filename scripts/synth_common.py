"""Shared helpers for the SYNTHETIC damaged-speech dataset (data/synthetic/).

Everything here is deterministic: splits and severities are derived from the
sentence files with fixed seeds, so every script (generation, degradation,
manifest, checks) agrees without sharing state.  Stdlib + numpy only, so it can
be imported from both the main venv and .venv-parler.

SYNTHETIC DATA: never use it for headline metrics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "synthetic"
SENT_DIR = SYN / "sentences"
LANGS = ("hi", "en", "ta")
CONDITIONS = ("whisper", "slurred", "noisy")
SEVERITIES = ("mild", "moderate", "severe")
SR = 16000
SEED = 20261129


def load_sentences(lang: str) -> list[dict]:
    p = SENT_DIR / f"{lang}.jsonl"
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_all_sentences() -> dict[str, list[dict]]:
    return {lg: load_sentences(lg) for lg in LANGS}


def clip_rng(clip_id: str, tag: str) -> np.random.Generator:
    h = hashlib.sha256(f"{SEED}|{clip_id}|{tag}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def assign_splits(sentences: dict[str, list[dict]]) -> dict[str, str]:
    """80/10/10 train/dev/test per sentence id, stratified by (lang, category).

    Fractional remainders are carried across categories inside a language so the
    overall share per language stays close to 10 % / 10 %.
    """
    out: dict[str, str] = {}
    for lang, rows in sentences.items():
        rng = np.random.default_rng(SEED + sum(map(ord, lang)))
        by_cat: dict[str, list[str]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r["id"])
        carry_t = carry_d = 0.0
        for cat in sorted(by_cat):
            ids = sorted(by_cat[cat])
            rng.shuffle(ids)
            n = len(ids)
            want_t = 0.1 * n + carry_t
            want_d = 0.1 * n + carry_d
            n_t = int(round(want_t))
            n_d = int(round(want_d))
            carry_t = want_t - n_t
            carry_d = want_d - n_d
            for i, sid in enumerate(ids):
                out[sid] = "test" if i < n_t else "dev" if i < n_t + n_d else "train"
    return out


def assign_severities(sentences: dict[str, list[dict]]) -> dict[tuple[str, str], str]:
    """Severity per (sentence id, condition): balanced thirds per (lang, condition)."""
    out: dict[tuple[str, str], str] = {}
    for lang, rows in sentences.items():
        ids = sorted(r["id"] for r in rows)
        for ci, cond in enumerate(CONDITIONS):
            rng = np.random.default_rng(SEED + 1000 * (ci + 1) + sum(map(ord, lang)))
            perm = list(rng.permutation(len(ids)))
            for rank, idx in enumerate(perm):
                out[(ids[idx], cond)] = SEVERITIES[rank % 3]
    return out


def clean_path(lang: str, sid: str) -> Path:
    return SYN / "clean" / lang / f"{sid}.wav"


def cond_path(cond: str, lang: str, sid: str) -> Path:
    return SYN / cond / lang / f"{sid}.wav"
