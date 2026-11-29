"""Hallucination guard and contextual biasing helpers (SAP Challenge 2025 style).

Pure CPU / no model: everything here works on text and numbers, so it is unit-testable.

* reliability  - Whisper's standard rules per hypothesis: compression ratio, mean log-prob, no-speech prob.
* fillers      - "uh-huh", "hmm", "Thank you.", "Subtitles by ..." are never a transcript.
* biasing      - short decoder prompt from personal vocabulary and the last turn.

Result policy (docs/asr-notes.md "Hallucination guard"): hypotheses that fail are REMOVED. When none is
left, `transcribe` returns ONE sentinel hypothesis (text "", score SENTINEL_SCORE) with
`ASRResult.no_speech=True, reliable=False`, so `hypotheses[0]` keeps working for existing consumers
(an empty string, never a filler) and the corrector answers "Didn't catch that".
"""

from __future__ import annotations

import gzip
import os
import re
import unicodedata
from dataclasses import dataclass

from ankahi.asr.metrics import normalize


def _env(name: str, default, cast):
    v = os.environ.get(name)
    return default if v is None or v == "" else cast(v)


SENTINEL_SCORE = -10.0


@dataclass(frozen=True)
class Policy:
    enabled: bool = True  # master switch (ANKAHI_ASR_GUARD=0 reproduces the pre-guard behaviour)
    vad_trim: bool = True
    # Whisper's standard rules
    cr_max: float = 2.4  # gzip compression ratio of the RAW (pre-collapse) text (Latin script: Whisper's value)
    cr_max_indic: float = 3.2  # Devanagari/Tamil: 3 UTF-8 bytes per letter and repetitive aksharas compress better (clean ta clip 2.45, p95 of hi 3.1)
    lp_min: float = -1.25  # mean token log-prob; below it a hypothesis is "unreliable" (Whisper: -1.0; -1.25 keeps far more dysarthric speech) ...
    ns_min: float = 0.6  # ... and no_speech > ns_min with lp < lp_ns is silence
    lp_ns: float = -1.0
    # soft backchannels ("ok", "yes", "thank you") survive only when the decode is confident
    soft_min_lp: float = -0.35
    soft_max_ns: float = 0.3
    # a no-speech prob this high with a mediocre decode is silence even when the text looks like words
    bias: bool = True
    bias_min_speech_s: float = 1.5  # shorter utterances get no prompt: it cost +4 pt WER on single dysarthric words


POLICY = Policy(
    enabled=bool(_env("ANKAHI_ASR_GUARD", 1, int)),
    vad_trim=bool(_env("ANKAHI_ASR_VAD", 1, int)),
    cr_max=_env("ANKAHI_ASR_CR_MAX", 2.4, float),
    cr_max_indic=_env("ANKAHI_ASR_CR_MAX_INDIC", 3.2, float),
    lp_min=_env("ANKAHI_ASR_LP_MIN", -1.25, float),
    ns_min=_env("ANKAHI_ASR_NS_MIN", 0.6, float),
    lp_ns=_env("ANKAHI_ASR_LP_NS", -1.0, float),
    soft_min_lp=_env("ANKAHI_ASR_SOFT_LP", -0.35, float),
    soft_max_ns=_env("ANKAHI_ASR_SOFT_NS", 0.3, float),
    bias=bool(_env("ANKAHI_ASR_BIAS", 1, int)),
)


# ------------------------------------------------------------------ numbers


def compression_ratio(text: str) -> float:
    """len(utf8) / len(gzip(utf8)), exactly Whisper's `compression_ratio` (high = repetitive)."""
    b = text.encode("utf-8")
    if not b:
        return 1.0
    return len(b) / max(1, len(gzip.compress(b)))


def unreliable(score: float, cr: float | None, no_speech_prob: float | None, policy: Policy | None = None, lang: str = "en") -> str | None:
    """Reason a hypothesis fails Whisper's rules, else None.

    rules: compression ratio > cr_max; no_speech > ns_min AND mean log-prob < lp_ns; mean log-prob < lp_min.
    `score` is the hypothesis score (mean token log-prob, minus nbest.LOOP_PENALTY if a loop was collapsed).
    """
    p = policy or POLICY
    if cr is not None and cr > (p.cr_max if lang == "en" else p.cr_max_indic):
        return "compression"
    if no_speech_prob is not None and no_speech_prob > p.ns_min and score < p.lp_ns:
        return "no_speech"
    if score < p.lp_min:
        return "low_logprob"
    return None


# ------------------------------------------------------------------ fillers / hallucinated boilerplate

# Non-lexical sounds: never a transcript, in any language.
_HARD_COMMON = {
    "uh", "um", "uhh", "umm", "uhm", "uhhh", "ummm", "er", "erm", "err", "ah", "aah", "ahh", "eh", "ehh", "oh", "ooh", "huh",
    "hm", "hmm", "hmmm", "hmmmm", "mm", "mmm", "mmmm", "mhm", "mhmm", "mmhmm", "mmhm", "hum", "ha", "aha", "ahem", "hmmmmm",
    "uh-huh", "uh-uh", "mm-hmm", "mm-hm", "mm-mm", "um-hum",
}
_HARD = {
    "en": set(),
    "hi": {"हम्म", "हम्", "हूँ", "हूं", "हुँ", "उह", "उम", "उम्", "अं", "अँ", "अम्म", "ऊँ", "ऊं", "आं", "आँ", "आह", "अह", "एं", "ऊ", "उं", "हम्मम", "म्म", "हँ", "हं",
           "hn", "hun", "hoon"},
    "ta": {"ம்ம்", "ம்ம்ம்", "ம்", "உம்", "ஹ்ம்", "ஹூம்", "ஆ", "ஊ", "ம்ம்ம்ம்", "ம்ஹூம்", "ஹம்", "ம்ஹும்", "அ", "ஆஆ"},
}
# Lexical backchannels / politeness: legitimate speech ("yes", "thank you" to a nurse) but also the commonest
# Whisper hallucination on silence. Suppressed only when the decode is not confident (see Policy.soft_*).
_SOFT_COMMON = {"ok", "okay", "okey", "yeah", "yep", "yup", "yes", "no", "you", "thanks", "thank", "bye", "goodbye", "so", "well",
                "right", "alright", "sure", "the", "i", "and", "oh", "a"}
_SOFT = {
    "en": set(),
    "hi": {"हाँ", "हां", "हा", "जी", "ओके", "ठीक", "है", "धन्यवाद", "शुक्रिया", "नहीं", "अच्छा", "और", "तो", "haan", "han", "ha", "ji", "thik", "hai",
           "nahi", "accha", "acha", "shukriya", "dhanyavad", "dhanyavaad"},
    "ta": {"ஆம்", "சரி", "நன்றி", "ஓகே", "இல்லை", "ம்", "வணக்கம்", "aam", "sari", "nandri"},
}
_BOILER = re.compile(
    r"(subtitles?\s+(by|from)|subtitled\s+by|captions?\s+by|captioned\s+by|transcri(bed|ption)\s+by|translated\s+by|amara\.org|"
    r"thanks?\s+for\s+watching|thank\s+you\s+for\s+watching|please\s+(like|subscribe)|like\s+and\s+subscribe|subscribe\s+to|"
    r"don'?t\s+forget\s+to\s+subscribe|see\s+you\s+(in\s+the\s+)?next|www\.|\.com\b|\.org\b|http|©|"
    r"सब्सक्राइब|चैनल\s+को|देखने\s+के\s+लिए\s+धन्यवाद|अगले\s+वीडियो|उपशीर्षक|"
    r"சந்தா|பார்த்ததற்கு\s+நன்றி|சப்ஸ்கிரைப்|வீடியோவை\s+பார்த்)",
    re.IGNORECASE,
)
_BRACKETED = re.compile(r"^\s*([\[\(\*♪].*?[\]\)\*♪]\s*)+$")
_PUNCT = re.compile(r"[^\wऀ-ॿ஀-௿'-]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFC", text.lower())
    t = _PUNCT.sub(" ", t)
    return [w.strip("-'") for w in t.split() if w.strip("-'")]


def _word_forms(w: str) -> list[str]:
    return [w] + (w.split("-") if "-" in w else [])


def filler_kind(text: str, lang: str) -> str | None:
    """"empty" | "hard" | "soft" | None.

    hard  = only non-lexical sounds / hallucinated boilerplate (always dropped)
    soft  = only backchannel words ("ok", "yes", "thank you", "haan"): dropped unless confident
    A hypothesis with at least one content word is None (kept)."""
    if _BOILER.search(text) or _BRACKETED.match(text):
        return "hard"
    words = _tokens(text)
    if not words:
        return "empty"
    hard = _HARD_COMMON | _HARD.get(lang, set())
    soft = _SOFT_COMMON | _SOFT.get(lang, set())
    kinds = []
    for w in words:
        parts = _word_forms(w)
        if any(p in hard for p in parts):
            kinds.append("hard")
        elif any(p in soft for p in parts):
            kinds.append("soft")
        else:
            return None
    return "hard" if all(k == "hard" for k in kinds) else "soft"


def is_filler(text: str, lang: str) -> bool:
    """True for empty text, non-lexical fillers and hallucinated boilerplate (the corrector's absolute rule)."""
    return filler_kind(text, lang) in ("empty", "hard")


# ------------------------------------------------------------------ biasing prompt

MAX_PROMPT_TOKENS = 40
HI_PHRASE_BIAS = bool(_env("ANKAHI_HI_BIAS_PHRASES", 0, int))  # add Hindi phrase-bank loanwords after the personal vocab
CONTEXT_TOKENS = 16  # at most this many tokens of the last turn; vocabulary gets the rest

_SCRIPT = {"en": r"[A-Za-z]", "hi": r"[ऀ-ॿ]", "ta": r"[஀-௿]"}


def _in_script(s: str, lang: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    ok = re.compile(_SCRIPT[lang])
    return sum(bool(ok.match(c)) for c in letters) / len(letters) >= 0.8


def build_prompt_text(lang: str, vocab: list[str] | None, context: str | None, tokenizer=None, max_tokens: int = MAX_PROMPT_TOKENS) -> str:
    """Short decoder-prompt text: personal vocabulary (names, phrases) then the last turn, in the language's script.

    Entries in another script are skipped (a Roman name in a Hindi prompt pushes Whisper to output Roman); for Hindi,
    Roman entries are first transliterated to Devanagari (bias_hi) instead of being dropped.
    Without a tokenizer, a character budget (~3 chars/token) is used instead of a token budget."""
    def ntok(s: str) -> int:
        return len(tokenizer.encode(" " + s, add_special_tokens=False)) if tokenizer is not None else -(-len(s) // 3)

    if lang == "hi":  # Roman names / English words -> the Devanagari IndicWhisper would write (see bias_hi)
        from ankahi.asr import bias_hi

        vocab = bias_hi.hi_vocab(vocab) + (bias_hi.phrase_bank_terms() if HI_PHRASE_BIAS and vocab else [])
    ctx = _ws(context or "")
    if ctx and not _in_script(ctx, lang):
        ctx = ""
    if ctx and ntok(ctx) > CONTEXT_TOKENS:
        words = ctx.split()
        while words and ntok(" ".join(words)) > CONTEXT_TOKENS:
            words.pop(0)  # keep the END of the last turn
        ctx = " ".join(words)
    budget = max_tokens - (ntok(ctx) + 1 if ctx else 0)
    picked: list[str] = []
    seen: set[str] = set()
    used = 0
    for v in vocab or []:
        v = _ws(v)
        k = v.lower()
        if not v or k in seen or not _in_script(v, lang):
            continue
        cost = ntok(v) + 1  # +1 for the separator
        if used + cost > budget:
            continue
        picked.append(v)
        seen.add(k)
        used += cost
    head = ", ".join(picked)
    return " ".join(x for x in (head + ("." if head and ctx else ""), ctx) if x).strip()


def _ws(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def strip_prompt_echo(text: str, prompt_text: str, lang: str) -> str:
    """Remove the biasing prompt if the decoder echoed it. The prompt is not part of the generated ids,
    so this only fires when the model re-generates it: as a prefix/suffix, or as the whole output.
    A short output that is just ONE vocabulary word ("Meera") is legitimate and kept."""
    if not prompt_text or not text:
        return text
    t, p = _ws(text), _ws(prompt_text)
    pk, tk = normalize(p, lang), normalize(t, lang)
    if not pk or not tk:
        return t
    if tk == pk or (len(tk.split()) >= 3 and tk in pk):  # whole output is (a chunk of) the prompt
        return ""
    if tk.startswith(pk + " "):
        return _ws(re.sub(r"^\W*" + r"\W*".join(map(re.escape, p.split())) + r"\W*", "", t, count=1, flags=re.IGNORECASE))
    if tk.endswith(" " + pk):
        return _ws(re.sub(r"\W*" + r"\W*".join(map(re.escape, p.split())) + r"\W*$", "", t, count=1, flags=re.IGNORECASE))
    return t
