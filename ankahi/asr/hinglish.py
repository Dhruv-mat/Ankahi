"""Hinglish-aware text normalisation and transliteration-aware WER/CER.

Why: the user speaks Hindi with English words mixed in. Strict WER counts "वॉशरूम" vs
"washroom", "कंबल" vs "कम्बल" or "फ़ोन" vs "फोन" as full word errors although the
listener (and the downstream LLM corrector) sees the same word. These helpers measure
how much of the Hindi WER is such spelling/script artefact. They are DIAGNOSTIC: the
strict metric stays the headline number.

Levels
------
strict    : metrics._normalize_strict (NFC, lowercase, punctuation out, Hindi nukta out).
indic     : strict + the rules in `normalize_indic`.
translit  : indic + every token mapped to a phonetic key (`phonetic_key`), so Devanagari
            and Latin spellings of the same sound compare equal.
"""

from __future__ import annotations

import functools
import re
import unicodedata

import jiwer

from ankahi.asr import metrics as _m

_ZW = "​‌‍⁠﻿"  # ZWSP, ZWNJ, ZWJ, WJ, BOM
_DEV_DIGITS = {ord(c): str(i) for i, c in enumerate("०१२३४५६७८९")}
_NASALS_DEV = {"ङ": "कखगघ", "ञ": "चछजझ", "ण": "टठडढ", "न": "तथदध", "म": "पफबभ"}
_VIRAMA = "्"
_NUKTA = "़"
_DEV = "[ऀ-ॿ]"


@functools.lru_cache(maxsize=4)
def _indic_normalizer(lang: str):
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

    return IndicNormalizerFactory().get_normalizer(lang)


def normalize_indic(text: str, lang: str = "hi") -> str:
    """Strict normalisation plus these rules (Hindi unless noted):

    1. indic-nlp-library normaliser (hi/ta): canonical nukta composition, removes
       ZWJ/ZWNJ/soft hyphen, candrabindu -> anusvara, canonical vowel/virama order.
    2. Remaining zero-width characters removed (all languages).
    3. Devanagari digits -> ASCII digits (४ -> 4).
    4. Nukta dropped (फ़->फ, ज़->ज, ड़->ड), done by the strict step.
    5. Candrabindu ँ -> anusvara ं (also catches input the library leaves alone).
    6. Homorganic nasal + virama + consonant -> anusvara: संत = सन्त, कंबल = कम्बल,
       ठंड = ठण्ड, गंगा = गङ्गा, पंजाब = पञ्जाब.
    7. Vowel-length folding ी->ि, ू->ु (and independent ई->इ, ऊ->उ): पानी = पानि. Kept
       out: ा/ै/ौ etc., which are real distinctions.
    8. ॉ/ऑ (English open-o) -> ो/ओ: डॉक्टर = डोक्टर.
    9. Word-final ये/यें -> ए/एं after a vowel sign (बुलाइये = बुलाइए, चाहिये = चाहिए).
    10. Punctuation and danda handled by the strict step.
    """
    t = unicodedata.normalize("NFC", text or "")
    for c in _ZW:
        t = t.replace(c, "")
    if lang in ("hi", "ta"):
        t = _indic_normalizer(lang).normalize(t)
    t = t.translate(_DEV_DIGITS)
    if lang == "hi":
        t = t.replace("ँ", "ं")
        for nas, conss in _NASALS_DEV.items():
            for c in conss:
                t = t.replace(nas + _VIRAMA + c, "ं" + c)
        t = t.replace("ी", "ि").replace("ू", "ु").replace("ई", "इ").replace("ऊ", "उ")
        t = t.replace("ॉ", "ो").replace("ऑ", "ओ")
        t = re.sub("(?<=[ािुेैोौृअ-औ])ये(?![ऀ-ॣ])", "ए", t)
        t = re.sub("(?<=[ािुेैोौृअ-औ])यें(?![ऀ-ॣ])", "एं", t)
    return _m._normalize_strict(t, lang)


# --------------------------------------------------------------------------------------
# Phonetic key
# --------------------------------------------------------------------------------------
_NUMBER_WORDS = {
    **{w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())},
    **{w: str(i) for i, w in enumerate("शून्य एक दो तीन चार पांच छह सात आठ नौ दस".split())},
    "पाँच": "5", "छः": "6", "छे": "6", "ek": "1", "teen": "3", "char": "4", "panch": "5",
    "paanch": "5", "saat": "7", "aath": "8", "nau": "9", "das": "10",
}  # fmt: skip
_VOW = set("aeiou")


def _dev_to_latin(tok: str) -> str:
    """Devanagari -> plain latin letters via ISO 15919 (indic_transliteration)."""
    from indic_transliteration import sanscript

    tok = unicodedata.normalize("NFC", tok)
    # ड़/ढ़ are flaps (~r); other nukta letters just fold to the base letter (-> z~j etc.)
    tok = tok.replace("ड" + _NUKTA, "र").replace("ढ" + _NUKTA, "र").replace("ड़", "र").replace("ढ़", "र")
    tok = tok.replace("ॉ", "ो").replace("ऑ", "ओ").replace("ऍ", "ए").replace("ॅ", "े")
    iso = sanscript.transliterate(tok, sanscript.DEVANAGARI, sanscript.ISO)
    iso = unicodedata.normalize("NFC", iso)
    iso = re.sub("([kgcṭḍtdbj])h", r"\1", iso)  # aspirate digraph -> one letter (h folds away anyway)
    iso = iso.replace("ai", "E").replace("au", "O")  # protect diphthongs from the schwa rules
    # drop the inherent word-final schwa (plain 'a', not long a-macron): samaya -> samay
    if iso.endswith("a"):
        iso = iso[:-1]
    # Hindi medial schwa deletion in V C a C V: kamara -> kamra, washarum -> washrum
    vow = "aeiouEOāīūēōôêĕŏ"
    cons = f"[^{vow}\s]"
    iso = re.sub(f"(?<=[{vow}])({cons})a(?={cons}[{vow}])", r"\1", iso)
    iso = iso.replace("E", "ai").replace("O", "au")
    iso = unicodedata.normalize("NFD", iso)
    # r-vocalic -> ri; candrabindu / anusvara / velar nasal -> n
    iso = iso.replace("r̥", "ri").replace("m̐", "n").replace("ṁ", "n").replace("ṅ", "n")
    return "".join(c for c in iso if not unicodedata.combining(c))


def _fold_latin(w: str) -> str:
    w = w.lower()
    w = re.sub(r"[^a-z0-9]", "", w)
    w = w.replace("igh", "i")
    w = re.sub(r"c(?=[eiy])", "s", w)  # soft c before the silent-e rule (office -> offise)
    if w.endswith("ge") and len(w) >= 4:
        w = w[:-2] + "je"
    # syllabic final -ble/-ple/-dle/-tle/-kle/-gle: table -> tabal
    w = re.sub(r"(?<=[^aeiou])le$", "al", w) if len(w) >= 4 else w
    # silent final e: after V+C (time, phone, name) or after rs/rc/ns/ls/rg/ng/rv/lv (nurse, horse, large)
    if len(w) >= 4 and w.endswith("e") and w[-2] not in _VOW and (
        w[-3] in _VOW or w[-3:-1] in ("rs", "rc", "ns", "ls", "rg", "ng", "rv", "lv")
    ):
        w = w[:-1]
    for a, b in (("chh", "c"), ("ch", "c"), ("sh", "s"), ("ph", "f"), ("ck", "k"), ("kh", "k"),
                 ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("jh", "j"), ("ng", "n"),
                 ("q", "k"), ("x", "ks"), ("z", "j")):  # fmt: skip
        w = w.replace(a, b)
    w = w.replace("c", "k")
    # w/v after a vowel and before a consonant or at the end is a vowel (now, how)
    w = re.sub(r"(?<=[aeiou])[wv](?![aeiou])", "a", w)
    w = w.replace("w", "v")
    # y: dropped in i/e + y + vowel (chahiye = chahie), vowel after a consonant (my, sky)
    w = re.sub(r"(?<=[ie])y(?=[aeiou])", "", w)
    if len(w) > 1:
        w = re.sub(r"(?<![aeiou])y", "a", w)
    w = re.sub(r"[aeiou]+", "a", w)
    # nasal before a consonant is n (kambal = kanbal = कंबल)
    w = re.sub(r"[mn](?=[^aeiou0-9])", "n", w)
    w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters
    return w


def phonetic_key(tok: str) -> str:
    """Canonical phonetic key of one token. Equal keys = 'same word, different spelling'.

    Pipeline: number words -> digits; Devanagari -> ISO 15919 (indic_transliteration) ->
    plain latin (inherent final schwa dropped, anusvara/candrabindu -> n); then folded:
    sibilants s/sh/ś/ṣ -> s, v/w, f/ph, j/z, c/k/q, aspirates (kh gh ch th dh bh jh) lose
    the h, dental/retroflex -> one series, nasal before consonant -> n, every vowel run
    -> one 'a' (kills length, ai/ay, o/au), silent final e dropped, doubled letters
    collapsed, y between vowels dropped. Consonant identity and vowel PRESENCE stay,
    so पानी != पान but वॉशरूम == washroom and टाइम == time.
    """
    if tok in _NUMBER_WORDS:
        return _NUMBER_WORDS[tok]
    if re.search(_DEV, tok):
        # ड़/ढ़ flaps ~ r must be taken out before the strict step strips the nukta
        tok = unicodedata.normalize("NFC", tok)
        for f in ("ड़", "ढ़", "ड़", "ढ़"):
            tok = tok.replace(f, "र")
        tok = normalize_indic(tok, "hi") or tok
        pieces = re.split(f"(?<={_DEV})(?=[A-Za-z])|(?<=[A-Za-z])(?={_DEV})", tok)
        return "".join(_fold_latin(_dev_to_latin(p) if re.search(_DEV, p) else p) for p in pieces)
    return _fold_latin(tok)


def _keys(text: str, lang: str) -> list[str]:
    return [phonetic_key(t) or t for t in normalize_indic(text, lang).split()]


def translit_wer(ref: str, hyp: str, lang: str = "hi") -> float:
    r, h = _keys(ref, lang), _keys(hyp, lang)
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.wer(" ".join(r), " ".join(h)))


def translit_cer(ref: str, hyp: str, lang: str = "hi") -> float:
    r, h = " ".join(_keys(ref, lang)), " ".join(_keys(hyp, lang))
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.cer(r, h))
