"""Language-ID check for synthetic speech (catches XTTS/IndicF5/Parler speaking the wrong language).

Uses the language-token logits of Whisper large-v3-turbo at the first decoder step, restricted to the
candidate set {en, hi, ur, ta, mr, bn}. Hindi and Urdu are acoustically near-identical, so "ur" counts as a
match for "hi" (and vice versa). The model is loaded lazily, once (GPU if >= 3 GB free, else CPU) and kept
in this module (call unload() to free it). Runs fully locally; audio never leaves the machine.

    detect_language(wav, sr) -> (lang, probs)      probs over the candidate set, softmax of the restricted logits
    check(wav, sr, expected) -> bool               True if the detected language is equivalent to `expected`
"""

from __future__ import annotations

import threading

import numpy as np

from ankahi import config

MODEL_ID = "openai/whisper-large-v3-turbo"
CANDIDATES = ("en", "hi", "ur", "ta", "mr", "bn")
EQUIV = {"hi": "hi", "ur": "hi"}  # equivalence classes; everything else maps to itself
MIN_FREE_VRAM_GB = 3.0

_lock = threading.Lock()
_state: dict = {}

__all__ = ["detect_language", "check", "unload", "CANDIDATES"]


def _canon(lang: str) -> str:
    return EQUIV.get(lang, lang)


def _load():
    with _lock:
        if _state:
            return _state
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = "cpu"
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            if free / 1e9 >= MIN_FREE_VRAM_GB:
                device = "cuda"
        dtype = torch.float16 if device == "cuda" else torch.float32
        kw = {"cache_dir": config.MODELS / "hf"}
        proc = WhisperProcessor.from_pretrained(MODEL_ID, **kw)
        model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, dtype=dtype, **kw).to(device).eval()
        tok = proc.tokenizer
        ids = [tok.convert_tokens_to_ids(f"<|{c}|>") for c in CANDIDATES]
        sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        _state.update(proc=proc, model=model, device=device, dtype=dtype, lang_ids=ids, sot=sot)
        return _state


def unload() -> None:
    with _lock:
        _state.clear()
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def detect_language(wav: np.ndarray, sr: int) -> tuple[str, dict[str, float]]:
    """Most likely language among CANDIDATES (raw label, so 'ur' is reported as 'ur') and its probabilities."""
    import librosa
    import torch

    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    y = y[: 16000 * 30]
    st = _load()
    feats = st["proc"](y, sampling_rate=16000, return_tensors="pt").input_features.to(st["device"], st["dtype"])
    dec = torch.tensor([[st["sot"]]], device=st["device"])
    with torch.inference_mode():
        logits = st["model"](input_features=feats, decoder_input_ids=dec).logits[0, -1].float()
    sel = torch.softmax(logits[st["lang_ids"]], dim=-1).cpu().numpy()
    probs = {c: float(p) for c, p in zip(CANDIDATES, sel)}
    return max(probs, key=probs.get), probs


def check(wav: np.ndarray, sr: int, expected: str) -> bool:
    """True if the detected language matches `expected` (hi ~ ur)."""
    lang, _ = detect_language(wav, sr)
    return _canon(lang) == _canon(expected)
