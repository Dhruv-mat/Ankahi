"""ASR model registry and lazy, single-slot loader.

VRAM plan: only ONE ASR model lives on the GPU at a time. Asking for a different
model unloads the current one (del + torch.cuda.empty_cache()) before loading.
fp16 on CUDA, fp32 on CPU.

Registry keys:
    turbo             openai/whisper-large-v3-turbo        (default for en)
    large-v3          openai/whisper-large-v3              (benchmark-only option)
    indicwhisper-hi   AI4Bharat Vistaar IndicWhisper (whisper-medium FT), local
    indicwhisper-ta   same, Tamil
"""

from __future__ import annotations

import gc
import logging
import shutil
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ankahi import config

log = logging.getLogger(__name__)

HF_CACHE = config.MODELS / "hf"
INDIC_DIR = config.MODELS / "indicwhisper"
INDIC_URLS = {
    "hi": "https://indicwhisper.objectstore.e2enetworks.net/hindi_models.zip",  # 4.26 GB
    "ta": "https://indicwhisper.objectstore.e2enetworks.net/tamil_models.zip",  # 1.41 GB
}
# Files we keep from the Vistaar zips (training state like rng_state/optimizer is skipped).
_INDIC_KEEP = {
    "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json", "normalizer.json",
    "pytorch_model.bin", "model.safetensors",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str  # reported in ASRResult.model_id
    source: str  # "hub" | "indicwhisper"
    lang: str | None = None  # for indicwhisper


REGISTRY: dict[str, ModelSpec] = {
    "turbo": ModelSpec("turbo", "openai/whisper-large-v3-turbo", "hub"),
    "large-v3": ModelSpec("large-v3", "openai/whisper-large-v3", "hub"),
    "indicwhisper-hi": ModelSpec("indicwhisper-hi", "ai4bharat/indicwhisper-medium-hi", "indicwhisper", "hi"),
    "indicwhisper-ta": ModelSpec("indicwhisper-ta", "ai4bharat/indicwhisper-medium-ta", "indicwhisper", "ta"),
}
DEFAULT_FOR_LANG = {"en": "turbo", "hi": "indicwhisper-hi", "ta": "indicwhisper-ta"}


def resolve(lang: str, model: str | None = None) -> ModelSpec:
    """Model key, HF id of a registered model, or None (= language default)."""
    if model is None:
        return REGISTRY[DEFAULT_FOR_LANG[lang]]
    if model in REGISTRY:
        return REGISTRY[model]
    for spec in REGISTRY.values():
        if spec.model_id == model:
            return spec
    raise ValueError(f"unknown ASR model {model!r}; choose from {sorted(REGISTRY)}")


# ---------------------------------------------------------------- IndicWhisper files


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=8 << 20)
    tmp.replace(dest)


def _find_model_dir(root: Path) -> Path | None:
    hits = sorted(p.parent for p in root.rglob("config.json"))
    return hits[0] if hits else None


def ensure_indicwhisper(lang: str) -> Path:
    """Download + extract the Vistaar zip once; return the HF-format model dir.

    The zip is deleted after extraction, and pytorch_model.bin is converted to
    model.safetensors (faster, safer loading)."""
    root = INDIC_DIR / lang
    found = _find_model_dir(root) if root.exists() else None
    if found is None:
        INDIC_DIR.mkdir(parents=True, exist_ok=True)
        zpath = INDIC_DIR / Path(INDIC_URLS[lang]).name
        if not zpath.exists():
            _download(INDIC_URLS[lang], zpath)
        with zipfile.ZipFile(zpath) as z:
            members = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name in _INDIC_KEEP]
            # The Hindi zip also ships whisper-large-hi-noldcil (3 GB); keep only the
            # whisper-medium "alldata" checkpoint named in the Vistaar README.
            want = [i for i in members if f"whisper-medium-{lang}_alldata" in i.filename]
            for info in want or members:
                z.extract(info, root)
        zpath.unlink()
        found = _find_model_dir(root)
        if found is None:
            raise RuntimeError(f"no config.json found after extracting {zpath}")
    bin_path = found / "pytorch_model.bin"
    if bin_path.exists() and not (found / "model.safetensors").exists():
        from transformers import WhisperForConditionalGeneration

        m = WhisperForConditionalGeneration.from_pretrained(found, dtype=torch.float16)
        m.save_pretrained(found, safe_serialization=True)
        del m
        bin_path.unlink()
    return found


# ---------------------------------------------------------------- loader


@dataclass
class Loaded:
    spec: ModelSpec
    model: object
    processor: object
    device: str
    dtype: torch.dtype
    load_ms: float
    adapters: set[str] = field(default_factory=set)  # LoRA adapter names injected into `model`


@dataclass
class _Stats:
    load_ms: dict[str, list[float]] = field(default_factory=dict)


_lock = threading.Lock()
_current: Loaded | None = None
STATS = _Stats()


def _device() -> str:
    if config.DEVICE.startswith("cuda") and torch.cuda.is_available():
        return config.DEVICE
    return "cpu"


def unload() -> None:
    global _current
    if _current is None:
        return
    _current = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def current() -> Loaded | None:
    return _current


def get(spec: ModelSpec) -> Loaded:
    """Return the loaded model for `spec`, swapping out any other ASR model."""
    global _current
    with _lock:
        if _current is not None and _current.spec.key == spec.key:
            return _current
        unload()
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device = _device()
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        t0 = time.perf_counter()
        if spec.source == "hub":
            src, kw = spec.model_id, {"cache_dir": HF_CACHE}
        else:
            src, kw = ensure_indicwhisper(spec.lang), {}
        processor = WhisperProcessor.from_pretrained(src, **kw)
        model = WhisperForConditionalGeneration.from_pretrained(src, dtype=dtype, **kw)
        model.to(device).eval()
        # Explicit decoder prompts are used for n-best (see nbest.py); older checkpoints
        # like IndicWhisper carry forced_decoder_ids that would conflict.
        model.generation_config.forced_decoder_ids = None
        model.config.forced_decoder_ids = None
        load_ms = round((time.perf_counter() - t0) * 1000, 1)
        STATS.load_ms.setdefault(spec.key, []).append(load_ms)
        log.info("loaded %s on %s (%s) in %.0f ms", spec.model_id, device, dtype, load_ms)
        _current = Loaded(spec, model, processor, device, dtype, load_ms)
        return _current
