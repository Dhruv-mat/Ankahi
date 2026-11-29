"""Personal phrase bank: enrol examples, score a query against every phrase, fuse audio + visual.

Layout (gitignored, under data/):  <root>/meta.json  +  <root>/ex_NNNN.npz  (+ visual_cache/)
A phrase may hold several examples (e.g. normal / whisper / mumbled); its score per scorer is the
max over its examples. Scores are z-normalised per modality over the bank's phrases before fusing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from ankahi.match import features as F
from ankahi.match.dtw import l2norm, sym_dtw
from ankahi.match.fusion import FusionParams, fuse

log = logging.getLogger(__name__)

ROOT = Path(os.environ.get("ANKAHI_PHRASEBANK_DIR", "data/phrasebank_index"))
# Defaults = parameters tuned on the 60-clip pilot (scripts/match_pilot.py, docs/match-notes.md);
# <root>/fusion_params.json (written by scripts/match_eval.py --save-params) overrides them.
DEFAULT_PARAMS = FusionParams(w_max=0.6, slope=16.0, q0=0.8, audio_scorer="dtw", visual_scorer="mean")


def _agg(vals: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, -np.inf)
    np.maximum.at(out, groups, vals)
    return out


def raw_scores(q: F.Feats, examples: list[F.Feats], groups: np.ndarray, n: int) -> dict:
    """{"audio": {"mean": (n,), "dtw": (n,)}, "visual": {...}} per-phrase raw similarities."""
    out: dict = {}
    for mod, fr, mn in (("audio", "a_frames", "a_mean"), ("visual", "v_frames", "v_mean")):
        qf = getattr(q, fr)
        idx = [i for i, e in enumerate(examples) if getattr(e, fr) is not None]
        if qf is None or not idx or len(set(groups[idx].tolist())) < n:
            continue  # modality missing for the query or for some phrase -> not used
        g = groups[idx]
        means = np.stack([getattr(examples[i], mn) for i in idx])
        c = means.mean(axis=0)
        cos = l2norm(means - c) @ l2norm(getattr(q, mn) - c)
        dtw = sym_dtw(qf.astype(np.float32), [getattr(examples[i], fr).astype(np.float32) for i in idx])
        out[mod] = {"mean": _agg(cos, g, n), "dtw": _agg(dtw, g, n)}
    return out


class PhraseBank:
    def __init__(self, root: str | os.PathLike | None = ROOT, params: FusionParams | None = None):
        self.root = Path(root) if root is not None else None
        self.phrases: dict[str, str] = {}  # phrase_id -> text (insertion ordered)
        self.examples: list[tuple[str, F.Feats, dict]] = []  # (phrase_id, feats, meta)
        self.params = params or self._load_params()
        if self.root is not None and (self.root / "meta.json").exists():
            self._load()

    # ------------------------------------------------------------ persistence
    def _load_params(self) -> FusionParams:
        p = self.root / "fusion_params.json" if self.root is not None else None
        if p is not None and p.exists():
            return FusionParams(**json.loads(p.read_text(encoding="utf-8")))
        return FusionParams(**DEFAULT_PARAMS.to_dict())

    def _load(self) -> None:
        meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.phrases = dict(meta["phrases"])
        for ex in meta["examples"]:
            self.examples.append((ex["phrase_id"], F.load(self.root / ex["file"], ex.get("info")), ex))

    def _save(self) -> None:
        if self.root is None:
            return
        meta = {"phrases": self.phrases, "examples": [m for _, _, m in self.examples],
                "params": self.params.to_dict(), "wavlm": F.WAVLM_ID, "layer": F.LAYER}
        (self.root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------ enrolment
    def add(self, phrase_id: str, text: str, feats: F.Feats, meta: dict | None = None) -> None:
        self.phrases[phrase_id] = text
        m = {"phrase_id": phrase_id, **(meta or {})}
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            m["file"] = f"ex_{len(self.examples):04d}.npz"
            m["info"] = {k: v for k, v in feats.info.items() if k in ("quality", "span")}
            F.save(feats, self.root / m["file"])
        self.examples.append((phrase_id, feats, m))
        self._save()

    def enroll(self, phrase_id: str, text: str, audio_path: str | os.PathLike, video_path=None, **meta) -> F.Feats:
        audio = F.load_audio(audio_path)
        v, r_v, vinfo = self._visual(video_path)
        f = F.build(audio, F.SR, v_frames=v, r_v=r_v)
        f.info.update(vinfo)
        self.add(phrase_id, text, f, {"audio_path": str(audio_path), "video_path": str(video_path) if video_path else None,
                                      "r_v": r_v, **meta})
        return f

    def _visual(self, video_path) -> tuple[np.ndarray | None, float, dict]:
        if not video_path:
            return None, 0.0, {}
        from ankahi.visual.avsr_client import AvsrUnavailable

        try:
            # one sub-folder per video: the worker names outputs by file stem (normal.npy, whisper.npy ...)
            sub = hashlib.md5(str(Path(video_path).resolve()).encode()).hexdigest()[:12]
            cache = (self.root / "visual_cache" / sub) if self.root is not None else None
            v, r_v, stats = F.load_visual(video_path, cache)
            return v, r_v, {"visual_stats": stats}
        except AvsrUnavailable as e:  # audio-only fallback
            log.warning("AVSR worker down, matching audio only: %s", e)
            return None, 0.0, {"visual_error": "unavailable"}

    # ------------------------------------------------------------ matching
    def score(self, q: F.Feats, exclude=None) -> tuple[list[str], dict]:
        ids = list(self.phrases)
        pos = {p: i for i, p in enumerate(ids)}
        ex = [(p, f) for p, f, m in self.examples if not (exclude and exclude(m))]
        groups = np.array([pos[p] for p, _ in ex])
        return ids, raw_scores(q, [f for _, f in ex], groups, len(ids))

    def match_feats(self, q: F.Feats, k: int = 3) -> list[tuple[str, str, float, dict]]:
        if not self.examples:
            return []
        t0 = time.perf_counter()
        ids, raw = self.score(q)
        fused, w_v, za, zv = fuse(raw.get("audio"), raw.get("visual"), q.q_a, q.r_v, self.params)
        order = np.argsort(-fused)[:k]
        ms = round((time.perf_counter() - t0) * 1000, 2)
        out = []
        for i in order:
            per = {"audio": None if za is None else round(float(za[i]), 3),
                   "visual": None if zv is None else round(float(zv[i]), 3),
                   "w_v": round(w_v, 3), "q_a": round(q.q_a, 3), "r_v": round(q.r_v, 3), "match_ms": ms}
            out.append((ids[i], self.phrases[ids[i]], round(float(fused[i]), 4), per))
        return out

    def match(self, audio: np.ndarray, sr: int = F.SR, video_path=None, k: int = 3, *,
              asr_logprob: float | None = None, no_speech_prob: float | None = None):
        v, r_v, _ = self._visual(video_path)
        q = F.build(np.asarray(audio, dtype=np.float32), sr, v_frames=v, r_v=r_v,
                    asr_logprob=asr_logprob, no_speech_prob=no_speech_prob)
        return self.match_feats(q, k)
