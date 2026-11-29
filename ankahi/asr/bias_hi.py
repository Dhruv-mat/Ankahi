"""Hindi biasing helpers: Devanagari forms of personal vocabulary for the Whisper decoder prompt.

IndicWhisper writes English loanwords and names in Devanagari (वॉशरूम, टाइम, कॉल, ध्रुव). A Roman entry in the prompt
pushes it to emit Roman, so Roman/English vocabulary is mapped to the Devanagari spelling it would output:
1. curated loanword map (`LOANWORDS`, spellings taken from the user's Hindi references / phrase bank),
2. otherwise a rule-based Roman -> Devanagari transliteration for names (ITRANS via indic_transliteration, with
   final -a read as long ा, ee/oo/aa folding, w -> v).
Hindi phrase-bank texts (eval/phrase_bank.csv) can add their loanwords as extra bias terms.
"""

from __future__ import annotations

import csv
import functools
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHRASE_BANK = ROOT / "eval" / "phrase_bank.csv"

LOANWORDS = {
    "washroom": "वॉशरूम", "bathroom": "बाथरूम", "toilet": "टॉयलेट", "time": "टाइम", "call": "कॉल", "phone": "फ़ोन",
    "mobile": "मोबाइल", "doctor": "डॉक्टर", "dr": "डॉक्टर", "nurse": "नर्स", "bed": "बेड", "please": "प्लीज़",
    "sorry": "सॉरी", "thanks": "थैंक्स", "thank": "थैंक", "ok": "ओके", "okay": "ओके", "hospital": "हॉस्पिटल",
    "medicine": "मेडिसिन", "tablet": "टैबलेट", "injection": "इंजेक्शन", "report": "रिपोर्ट", "room": "रूम",
    "ward": "वार्ड", "icu": "आईसीयू", "light": "लाइट", "fan": "फैन", "ac": "एसी", "tv": "टीवी", "water": "वॉटर",
    "oxygen": "ऑक्सीजन", "emergency": "इमरजेंसी", "ambulance": "एम्बुलेंस", "appointment": "अपॉइंटमेंट",
    "chair": "चेयर", "wheelchair": "व्हीलचेयर", "blanket": "ब्लैंकेट", "pillow": "पिलो", "coffee": "कॉफ़ी",
    "tea": "टी", "lunch": "लंच", "dinner": "डिनर", "breakfast": "ब्रेकफास्ट", "message": "मैसेज", "video": "वीडियो",
    "hello": "हैलो", "hi": "हाय", "bye": "बाय", "mom": "मॉम", "dad": "डैड", "papa": "पापा", "mummy": "मम्मी",
    "physio": "फिज़ियो", "physiotherapy": "फिज़ियोथेरेपी", "pain": "पेन", "bill": "बिल", "card": "कार्ड",
    "bag": "बैग", "bus": "बस", "car": "कार", "taxi": "टैक्सी", "online": "ऑनलाइन", "internet": "इंटरनेट",
    "wifi": "वाईफ़ाई", "charger": "चार्जर", "battery": "बैटरी", "remote": "रिमोट", "switch": "स्विच", "door": "डोर",
    "window": "विंडो", "kitchen": "किचन", "market": "मार्केट", "school": "स्कूल", "office": "ऑफिस", "bank": "बैंक",
    "sir": "सर", "madam": "मैडम", "ji": "जी", "ice": "आइस", "juice": "जूस", "milk": "मिल्क", "sugar": "शुगर",
    "bp": "बीपी", "sugar level": "शुगर लेवल", "check": "चेक", "checkup": "चेकअप", "test": "टेस्ट",
    "x-ray": "एक्स-रे", "scan": "स्कैन", "mri": "एमआरआई", "ct": "सीटी", "ecg": "ईसीजी",
}  # fmt: skip

_DEV = re.compile(r"[ऀ-ॿ]")
_LAT = re.compile(r"[A-Za-z]")


def has_latin(s: str) -> bool:
    return bool(_LAT.search(s))


def _itrans(word: str) -> str:
    from indic_transliteration import sanscript

    w = word.lower().replace("w", "v")
    w = w.replace("ee", "I").replace("oo", "U").replace("aa", "A")
    w = re.sub(r"(?<=[^aeiouAIU])a$", "A", w)  # Meera / Sharma / Kavita: final -a is long
    w = w.replace("sh", "sh").replace("chh", "Ch")
    d = sanscript.transliterate(w, sanscript.ITRANS, sanscript.DEVANAGARI)
    return d[:-1] if d.endswith("्") else d  # Hindi drops the word-final schwa: ध्रुव, not ध्रुव्


@functools.lru_cache(maxsize=512)
def to_devanagari_word(word: str) -> str:
    """Devanagari spelling IndicWhisper would use for one Roman word; Devanagari input is returned unchanged."""
    word = unicodedata.normalize("NFC", word.strip())
    if not word or not has_latin(word):
        return word
    k = re.sub(r"[^a-z\-]", "", word.lower())
    if k in LOANWORDS:
        return LOANWORDS[k]
    w = re.sub(r"[^A-Za-z]", "", word)
    return _itrans(w) if w else word


def to_devanagari(entry: str) -> str:
    """Map every Roman word of a vocabulary entry to Devanagari ('Dhruv Mathur' -> 'ध्रुव मथुर' style; loanwords via the map)."""
    entry = re.sub(r"\s+", " ", entry or "").strip()
    if not entry or not has_latin(entry):
        return entry
    if entry.lower() in LOANWORDS:
        return LOANWORDS[entry.lower()]
    return " ".join(to_devanagari_word(w) for w in entry.split())


def hi_vocab(vocab: list[str] | None) -> list[str]:
    """Personal vocabulary as Devanagari bias terms (Roman entries transliterated); order kept, de-duplicated."""
    out, seen = [], set()
    for v in vocab or []:
        d = to_devanagari(v)
        if d and d not in seen and _DEV.search(d):
            seen.add(d)
            out.append(d)
    return out


@functools.lru_cache(maxsize=1)
def _bank_rows() -> tuple[str, ...]:
    if not PHRASE_BANK.exists():
        return ()
    with PHRASE_BANK.open(encoding="utf-8", newline="") as f:
        return tuple(r["text"].strip() for r in csv.DictReader(f) if r.get("lang") == "hi" and r.get("text"))


def phrase_bank_terms(max_terms: int = 12) -> list[str]:
    """Hindi phrase-bank bias terms: the Devanagari loanwords of the bank phrases (ॉ/ऑ words or known loanwords).

    Words, not whole phrases: the decoder prompt budget is ~40 tokens."""
    known = set(LOANWORDS.values())
    out: list[str] = []
    for phrase in _bank_rows():
        for w in re.findall(r"[ऀ-ॿ]+", phrase):
            if (("ॉ" in w or "ऑ" in w or w in known) and w not in out):
                out.append(w)
    return out[:max_terms]
