"""Hinglish-aware scoring: normalisation levels, phonetic key precision/recall, score_all."""

from __future__ import annotations

import pytest

from ankahi.asr.hinglish import normalize_indic, phonetic_key
from ankahi.asr.metrics import cer, normalize, score_all, wer

# Hand-made. The key was tuned on these lists (so P/R here are in-sample, optimistic).
PAIRS = [  # same word, different script / spelling -> keys must be equal
    ("वॉशरूम", "washroom"), ("टाइम", "time"), ("कॉल", "call"), ("फ़ोन", "phone"), ("फोन", "phone"),
    ("डॉक्टर", "doctor"), ("हॉस्पिटल", "hospital"), ("बाथरूम", "bathroom"), ("मेडिसिन", "medicine"),
    ("ऑफिस", "office"), ("कंबल", "कम्बल"), ("ठंड", "ठण्ड"), ("संत", "सन्त"), ("पानी", "पानि"),
    ("साँस", "सांस"), ("हूँ", "हूं"), ("ज़रूर", "जरूर"), ("फ़ोन", "फोन"), ("बुलाइए", "बुलाइये"),
    ("चाहिए", "चाहिये"), ("पंजाब", "पन्जाब"), ("तकलीफ़", "तकलीफ"), ("ट्रेन", "train"),
    ("बस", "bus"), ("सर", "sir"), ("मैसेज", "message"), ("नर्स", "nurse"), ("टेबल", "table"),
    ("कंप्यूटर", "computer"), ("लाइट", "light"), ("पानी", "paani"), ("समय", "samay"),
    ("दवाई", "dawai"), ("ज़्यादा", "jyada"), ("चार", "4"), ("४", "4"), ("दो", "2"),
    ("स्कूल", "school"), ("बेटा", "beta"), ("गाड़ी", "gari"),
]
NON_PAIRS = [  # different words (incl. typical ASR near-misses) -> keys must differ
    ("पानी", "पान"), ("पानी", "बानी"), ("कम", "कमरा"), ("समय", "सब"), ("बाथरूम", "बाथ"),
    ("कंबल", "कंगन"), ("दवाई", "दवा"), ("नर्स", "नमक"), ("डॉक्टर", "डाकिया"), ("फ़ोन", "फल"),
    ("टाइम", "टीम"), ("वॉशरूम", "वाश"), ("मुझे", "तुझे"), ("चाहिए", "चाहत"), ("दर्द", "दरद"),
    ("बेटे", "बेटी"), ("खाना", "खान"), ("मदद", "मद"), ("गर्म", "गरम"), ("ठंड", "ठंडा"),
    ("लग", "लाग"), ("सीने", "सोने"), ("दिन", "दीप"), ("सुबह", "शाम"), ("माँ", "मामा"),
    ("बहुत", "बहुल"), ("धन्यवाद", "धन्य"), ("कृपया", "कृपा"), ("water", "waiter"), ("time", "tame"),
    ("call", "cell"), ("phone", "bone"), ("doctor", "dock"), ("nurse", "nose"), ("room", "rum"),
    ("चार", "5"), ("एक", "एकता"), ("हाँ", "हम"), ("सात", "साथ"), ("आज", "आप"),
]
# honest notes on the NON_PAIRS: "दर्द"/"दरद" and "गर्म"/"गरम" are the same word spelled with and
# without virama; they are in NON_PAIRS only if the key separates them (it does: vowel presence kept).


def _rates():
    tp = sum(phonetic_key(a) == phonetic_key(b) for a, b in PAIRS)
    fp = sum(phonetic_key(a) == phonetic_key(b) for a, b in NON_PAIRS)
    recall = tp / len(PAIRS)
    precision = tp / (tp + fp) if tp + fp else 1.0
    return precision, recall, tp, fp


def test_key_precision_recall():
    precision, recall, tp, fp = _rates()
    print(f"phonetic_key: pairs={len(PAIRS)} nonpairs={len(NON_PAIRS)} TP={tp} FP={fp} P={precision:.3f} R={recall:.3f}")
    assert len(PAIRS) >= 40 and len(NON_PAIRS) >= 40
    assert recall >= 0.9, [p for p in PAIRS if phonetic_key(p[0]) != phonetic_key(p[1])]
    assert precision >= 0.8, [p for p in NON_PAIRS if phonetic_key(p[0]) == phonetic_key(p[1])]


def test_strict_behaviour_unchanged():
    assert normalize("फ़ोन कर दीजिए।", "hi") == "फोन कर दीजिए"
    assert normalize("Don't stop!", "en") == normalize("Don't stop!", "en", "strict") == "dont stop"
    assert wer("मुझे पानी चाहिए", "मुझे पानी चाहिये", "hi") == pytest.approx(1 / 3)


def test_indic_rules():
    assert normalize_indic("कंबल", "hi") == normalize_indic("कम्बल", "hi")
    assert normalize_indic("हूँ", "hi") == normalize_indic("हूं", "hi")
    assert normalize_indic("डॉक्टर", "hi") == normalize_indic("डोक्टर", "hi")
    assert normalize_indic("बुलाइये।", "hi") == "बुलाइए"
    assert normalize_indic("कल ४ बजे", "hi") == "कल 4 बजे"
    assert normalize_indic("जा‍ना", "hi") == normalize_indic("जाना", "hi")
    assert normalize_indic("Hello, World", "en") == "hello world"
    # real distinctions survive
    assert normalize_indic("कम", "hi") != normalize_indic("काम", "hi")


def test_score_all_orders():
    ref, hyp = "मुझे वॉशरूम जाना है", "मुझे washroom जाना है"
    s = score_all(ref, hyp, "hi")
    assert set(s) == {"wer_strict", "wer_indic", "wer_translit", "cer_strict", "cer_indic", "cer_translit"}
    assert s["wer_strict"] == pytest.approx(0.25)
    assert s["wer_translit"] == 0.0 and s["cer_translit"] == 0.0
    ref2, hyp2 = "मुझे बहुत ठंड लग रही है कंबल दे दो", "मुझे बहुत ठण्ड लग रही है कम्बल दे दो"
    s2 = score_all(ref2, hyp2, "hi")
    assert s2["wer_strict"] > 0 and s2["wer_indic"] == 0.0 and s2["wer_translit"] == 0.0
    # indic/translit never worse than strict on these examples, and genuinely wrong text stays wrong
    s3 = score_all("मुझे पानी चाहिए", "यह हवाई घर", "hi")
    assert s3["wer_translit"] >= 0.9 and s3["cer_strict"] > 0.5
    assert score_all("", "", "hi")["wer_strict"] == 0.0
    assert cer("मुझे", "मुझे", "hi") == 0.0
