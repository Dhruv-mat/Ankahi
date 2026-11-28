"""Build and validate the synthetic damaged-speech text corpus (hi / en / ta).

Sources (hand-written, one `category|text` per line, `#` comments allowed):
    data/synthetic/sentences/src/{lang}_*.txt

Outputs (with --build):
    data/synthetic/sentences/{lang}.jsonl   {id, lang, text, category, n_words}
    eval/synthetic_sentences/{lang}.jsonl   same rows (text only, safe to commit)

Validation (always): counts per language/category, script check, no digits,
length distribution, exact + near dedupe, exclusion against eval/prompts.csv
(exact + near-paraphrase incl. the 10 prompt meanings) and against every TORGO
transcription (exact after normalisation; no single-word sentences).
Exits non-zero on any violation.

    uv run python scripts/synth_sentences_check.py [--build]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/synthetic/sentences/src"
OUT = ROOT / "data/synthetic/sentences"
EVAL_OUT = ROOT / "eval/synthetic_sentences"
PROMPTS = ROOT / "eval/prompts.csv"
TORGO_GLOB = str(ROOT / "data/torgo/data/*.parquet")

LANGS = ("hi", "en", "ta")
CATEGORIES = ("needs", "symptoms", "medicine", "clinical", "family",
              "daily", "emotion", "numbers", "social")
MIN_PER_LANG = 480
MIN_CAT_SHARE = 0.04
# share bounds per length bucket: short 2-4, medium 5-10, long 11-20 words
BUCKETS = {"short": (2, 4, 0.15, 0.28), "medium": (5, 10, 0.45, 0.65),
           "long": (11, 20, 0.18, 0.32)}
NEAR_DUP = 0.85        # SequenceMatcher ratio within a language
NEAR_PROMPT = 0.62     # ratio vs a prompt text / meaning (with shared words)
NEAR_PROMPT_STRONG = 0.75  # ratio vs a prompt text / meaning (on its own)
PROMPT_JACCARD = 0.6   # content-token Jaccard vs a prompt text / meaning

EN_STOP = set("""a an the i i'm im me my is am are was it it's its to of in on
for and or please can could you your will would be have has do does don't dont
some this that so very really""".split())


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(" " if unicodedata.category(c).startswith(("P", "S")) and c != "'"
                   else c for c in text)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str, lang: str) -> set[str]:
    toks = set(norm(text).split())
    return toks - EN_STOP if lang == "en" else toks


def bucket(n: int) -> str | None:
    for name, (lo, hi, _, _) in BUCKETS.items():
        if lo <= n <= hi:
            return name
    return None


def script_ok(text: str, lang: str) -> bool:
    for c in text:
        if c.isspace() or not unicodedata.category(c).startswith(("L", "M")):
            continue  # punctuation / spaces are checked elsewhere
        cp = ord(c)
        if lang == "hi" and not (0x0900 <= cp <= 0x097F):
            return False
        if lang == "ta" and not (0x0B80 <= cp <= 0x0BFF):
            return False
        if lang == "en" and cp > 0x7F:
            return False
    if lang == "en" and any(ord(c) > 0x7F for c in text):
        return False
    return True


def has_digit(text: str) -> bool:
    return any(unicodedata.category(c) == "Nd" for c in text)


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        rows = []
        for f in sorted(SRC.glob(f"{lang}_*.txt")):
            for ln, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                cat, sep, text = line.partition("|")
                if not sep:
                    sys.exit(f"{f.name}:{ln}: missing '|'")
                text = unicodedata.normalize("NFC", text.strip())
                rows.append({"id": f"{lang}_{len(rows) + 1:04d}", "lang": lang,
                             "text": text, "category": cat.strip(),
                             "n_words": len(text.split())})
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (OUT / f"{lang}.jsonl").write_text(body, encoding="utf-8")
        (EVAL_OUT / f"{lang}.jsonl").write_text(body, encoding="utf-8")
        print(f"built {lang}: {len(rows)} rows")


def load_prompts() -> dict[str, list[str]]:
    """Per-language reference texts: prompt rows + (for en) the hi meanings."""
    refs: dict[str, list[str]] = {l: [] for l in LANGS}
    with PROMPTS.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if "{" in row["text"]:
                continue
            refs[row["lang"]].append(row["text"])
            if row.get("meaning"):
                refs["en"].append(row["meaning"])
    return refs


def load_torgo() -> set[str]:
    import pyarrow.parquet as pq
    files = sorted(glob.glob(TORGO_GLOB))
    if not files:
        sys.exit(f"no TORGO parquet files at {TORGO_GLOB}")
    out: set[str] = set()
    for f in files:
        for t in pq.read_table(f, columns=["transcription"]).column(0).to_pylist():
            if t:
                out.add(norm(t))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="rebuild jsonl from src/")
    args = ap.parse_args()
    if args.build:
        build()

    prompts = load_prompts()
    all_prompt_norm = {norm(t) for ts in prompts.values() for t in ts}
    torgo = load_torgo()
    violations: list[str] = []
    excl_prompt = excl_torgo = 0

    def bad(msg: str) -> None:
        violations.append(msg)

    for lang in LANGS:
        path = OUT / f"{lang}.jsonl"
        if not path.exists():
            bad(f"{lang}: missing {path}")
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        eval_path = EVAL_OUT / f"{lang}.jsonl"
        if not eval_path.exists() or eval_path.read_text(encoding="utf-8") != path.read_text(encoding="utf-8"):
            bad(f"{lang}: eval copy missing or out of date ({eval_path})")
        n = len(rows)
        cats = Counter(r["category"] for r in rows)
        bks = Counter(bucket(r["n_words"]) for r in rows)
        print(f"\n[{lang}] {n} sentences")
        print("  categories: " + ", ".join(f"{c}={cats.get(c, 0)}" for c in CATEGORIES))
        print("  lengths:    " + ", ".join(
            f"{b}={bks.get(b, 0)} ({bks.get(b, 0) / max(n, 1):.0%})" for b in BUCKETS))
        if n < MIN_PER_LANG:
            bad(f"{lang}: only {n} sentences (< {MIN_PER_LANG})")
        for c in cats:
            if c not in CATEGORIES:
                bad(f"{lang}: unknown category {c!r}")
        for c in CATEGORIES:
            if cats.get(c, 0) < MIN_CAT_SHARE * n:
                bad(f"{lang}: category {c} has {cats.get(c, 0)} (< {MIN_CAT_SHARE:.0%})")
        for b, (_, _, lo, hi) in BUCKETS.items():
            share = bks.get(b, 0) / max(n, 1)
            if not lo <= share <= hi:
                bad(f"{lang}: {b} share {share:.0%} outside [{lo:.0%}, {hi:.0%}]")

        ids = Counter(r["id"] for r in rows)
        for i, k in ids.items():
            if k > 1:
                bad(f"{lang}: duplicate id {i}")
        seen: dict[str, str] = {}
        normed = []
        for r in rows:
            t, rid = r["text"], r["id"]
            if r.get("lang") != lang or r.get("n_words") != len(t.split()):
                bad(f"{rid}: bad lang/n_words field")
            if bucket(r["n_words"]) is None:
                bad(f"{rid}: {r['n_words']} words outside 2-20 ({t})")
            if not script_ok(t, lang):
                bad(f"{rid}: wrong script: {t}")
            if has_digit(t):
                bad(f"{rid}: contains digits: {t}")
            nt = norm(t)
            normed.append((rid, nt))
            if nt in seen:
                bad(f"{rid}: exact duplicate of {seen[nt]}: {t}")
            seen[nt] = rid
            # exclusion (a): eval/prompts.csv
            hit = nt in all_prompt_norm
            if not hit:
                for p in prompts[lang]:
                    pn = norm(p)
                    ratio = SequenceMatcher(None, nt, pn).ratio()
                    pt, st = tokens(p, lang), tokens(t, lang)
                    jac = len(pt & st) / max(len(pt | st), 1)
                    # character similarity alone is noisy on short strings, so a
                    # ratio hit also needs some shared content words
                    if ratio >= NEAR_PROMPT_STRONG or jac >= PROMPT_JACCARD or \
                            (ratio >= NEAR_PROMPT and jac >= 0.25):
                        hit = True
                        bad(f"{rid}: near-paraphrase of prompt '{p}' "
                            f"(ratio={ratio:.2f}, jaccard={jac:.2f}): {t}")
                        break
            else:
                bad(f"{rid}: equals a prompt row: {t}")
            excl_prompt += hit
            # exclusion (b): TORGO
            if nt in torgo:
                excl_torgo += 1
                bad(f"{rid}: matches a TORGO prompt: {t}")
        # near duplicates within the language
        for i in range(len(normed)):
            ri, a = normed[i]
            for j in range(i + 1, len(normed)):
                rj, b = normed[j]
                sm = SequenceMatcher(None, a, b)
                if sm.real_quick_ratio() >= NEAR_DUP and sm.quick_ratio() >= NEAR_DUP \
                        and sm.ratio() >= NEAR_DUP:
                    bad(f"{ri}/{rj}: near-duplicates: '{a}' ~ '{b}'")

    print(f"\nexclusion hits: prompts.csv={excl_prompt}, TORGO={excl_torgo} "
          f"(TORGO set: {len(torgo)} normalised prompts)")
    if violations:
        print(f"\n{len(violations)} VIOLATION(S):")
        for v in violations:
            print("  - " + v)
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
