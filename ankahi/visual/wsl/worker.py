"""Auto-AVSR worker (FastAPI). Runs in WSL: 127.0.0.1:8020 (WSL2 forwards localhost to Windows).

  source ~/avsr/venv/bin/activate && python -m uvicorn worker:app --app-dir <repo>/ankahi/visual/wsl --port 8020
Model is loaded once at startup. Video paths are WSL paths (/mnt/c/...); the Windows client translates them.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import core

REPO = Path(__file__).resolve().parents[3]
FEATS = Path(os.environ.get("AVSR_FEATS_DIR", REPO / "data" / "visual_feats" / "adhoc"))
app = FastAPI(title="ankahi-avsr")
_m: core.AVSR | None = None


@app.on_event("startup")
def _load():
    global _m
    _m = core.AVSR()


class FeatReq(BaseModel):
    video: str
    out_dir: str | None = None


class VsrReq(BaseModel):
    video: str
    nbest: int = 5


def _check(p: str) -> str:
    if not os.path.isfile(p):
        raise HTTPException(404, f"video not found in WSL: {p}")
    return p


@app.get("/health")
def health():
    return {"ok": _m is not None, "device": getattr(_m, "device", None), "ckpt": core.CKPT.name}


@app.post("/features")
def features(req: FeatReq):
    r = _m.run(_check(req.video), nbest=0)
    if r["feats"] is None:
        return {"ok": False, "stats": r["stats"], "error": r["stats"].get("error")}
    out = Path(req.out_dir) if req.out_dir else FEATS
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(req.video).stem
    fp, mp = out / f"{stem}.npy", out / f"{stem}_mean.npy"
    np.save(fp, r["feats"].astype(np.float32))
    np.save(mp, r["feats"].mean(0).astype(np.float32))
    return {"ok": True, "feats_path": str(fp), "mean_path": str(mp), "shape": list(r["feats"].shape), "stats": r["stats"]}


@app.post("/vsr")
def vsr(req: VsrReq):
    r = _m.run(_check(req.video), nbest=max(1, req.nbest), want_feats=False)
    return {"ok": bool(r["nbest"]), "nbest": r["nbest"], "stats": r["stats"]}
