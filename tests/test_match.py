"""Phrase-bank matching: DTW, fusion weighting, enrol/match round-trip (synthetic embeddings, no model)."""

from __future__ import annotations

import numpy as np
import pytest

from ankahi.match import protocol as P
from ankahi.match.bank import PhraseBank
from ankahi.match.dtw import dtw_cost, naive_dtw_cost, sym_dtw
from ankahi.match.features import Feats, cmn
from ankahi.match.fusion import FusionParams, audio_quality, fuse, visual_weight, zscore

rng = np.random.default_rng(0)


def seq(n: int, d: int = 16, seed: int | None = None) -> np.ndarray:
    r = np.random.default_rng(seed) if seed is not None else rng
    return r.normal(size=(n, d)).astype(np.float32)


# ------------------------------------------------------------------ DTW
def test_dtw_identical_is_zero():
    x = seq(20)
    assert dtw_cost(x, x) == pytest.approx(0.0, abs=1e-5)
    assert sym_dtw(x, [x])[0] == pytest.approx(1.0, abs=1e-5)


def test_dtw_time_stretch_is_free():
    x = seq(15)
    slow = np.repeat(x, 2, axis=0)  # same content at half speed
    assert dtw_cost(slow, x) == pytest.approx(0.0, abs=1e-5)  # rows slower than columns: allowed
    assert dtw_cost(x, slow) == pytest.approx(0.0, abs=1e-5)  # rows 2x faster: allowed via (1,2) steps
    assert sym_dtw(x, [slow])[0] == pytest.approx(1.0, abs=1e-5)


def test_dtw_subsequence_tolerant():
    x = seq(12)
    ref = np.concatenate([seq(10), x, seq(10)])  # query embedded in a longer reference
    assert dtw_cost(x, ref) == pytest.approx(0.0, abs=1e-5)  # free start / free end on the columns
    assert dtw_cost(ref, x) > 0.2  # but the reverse direction pays for the uncovered parts


def test_dtw_matches_naive_reference():
    for _ in range(5):
        a, b = seq(int(rng.integers(3, 15))), seq(int(rng.integers(3, 15)))
        assert dtw_cost(a, b) == pytest.approx(naive_dtw_cost(a, b), abs=1e-5)


def test_sym_dtw_batched_equals_single_and_ranks_correctly():
    q = seq(18, seed=1)
    refs = [seq(25, seed=2), q + 0.05 * seq(18, seed=3), seq(9, seed=4)]
    batched = sym_dtw(q, refs)
    single = [sym_dtw(q, [r])[0] for r in refs]
    assert np.allclose(batched, single, atol=1e-5)
    assert int(np.argmax(batched)) == 1


# ------------------------------------------------------------------ fusion
def test_visual_weight_monotonic_in_audio_quality():
    p = FusionParams(w_max=0.6, slope=16.0, q0=0.8)
    ws = [visual_weight(q, 1.0, p) for q in np.linspace(0, 1, 21)]
    assert all(a >= b for a, b in zip(ws, ws[1:]))
    assert ws[0] > ws[-1]
    assert all(0.0 <= w <= p.w_max for w in ws)


def test_visual_weight_scales_with_visual_reliability():
    p = FusionParams(w_max=0.6, slope=8.0, q0=0.5)
    assert visual_weight(0.3, 0.0, p) == 0.0
    assert visual_weight(0.3, 0.1, p) < visual_weight(0.3, 0.4, p) <= visual_weight(0.3, 0.9, p)


def test_fuse_low_quality_audio_leans_on_visual():
    audio = {"mean": np.array([1.0, 0.0, 0.0]), "dtw": np.array([1.0, 0.0, 0.0])}  # audio says phrase 0
    vis = {"mean": np.array([0.0, 0.0, 1.0]), "dtw": np.array([0.0, 0.0, 1.0])}  # video says phrase 2
    p = FusionParams(w_max=0.9, slope=16.0, q0=0.5)
    assert np.argmax(fuse(audio, vis, q_a=0.95, r_v=1.0, p=p)[0]) == 0
    assert np.argmax(fuse(audio, vis, q_a=0.05, r_v=1.0, p=p)[0]) == 2
    assert np.argmax(fuse(audio, vis, q_a=0.05, r_v=0.0, p=p)[0]) == 0  # mouth not visible: ignore video


def test_zscore_and_audio_quality():
    z = zscore(np.array([1.0, 2.0, 3.0]))
    assert z.mean() == pytest.approx(0.0) and z.std() == pytest.approx(1.0)
    t = np.arange(16000) / 16000
    voiced = (0.3 * np.sin(2 * np.pi * 150 * t) * (t > 0.3) * (t < 0.7)).astype(np.float32)
    noise = (0.3 * np.random.default_rng(1).normal(size=16000) * (t > 0.3) * (t < 0.7)).astype(np.float32)
    assert audio_quality(voiced)["voiced_frac"] > audio_quality(noise)["voiced_frac"]


# ------------------------------------------------------------------ bank round-trip
def make_feats(proto: np.ndarray, noise: float, seed: int, q_a: float = 0.9, stretch: int = 1) -> Feats:
    r = np.random.default_rng(seed)
    x = np.repeat(proto, stretch, axis=0) + noise * r.normal(size=(proto.shape[0] * stretch, proto.shape[1]))
    return Feats(a_frames=cmn(x), a_mean=x.mean(0).astype(np.float32), q_a=q_a)


def test_enroll_match_roundtrip(tmp_path):
    protos = {f"p{i}": seq(20, seed=100 + i) for i in range(6)}
    bank = PhraseBank(root=tmp_path / "bank")
    for i, (pid, pr) in enumerate(protos.items()):
        bank.add(pid, f"phrase {i}", make_feats(pr, 0.1, seed=i))
    q = make_feats(protos["p3"], 0.3, seed=99, stretch=2)
    res = bank.match_feats(q, k=3)
    assert len(res) == 3 and res[0][0] == "p3" and res[0][1] == "phrase 3"
    assert res[0][2] >= res[1][2] >= res[2][2]
    assert set(res[0][3]) >= {"audio", "visual", "w_v", "q_a", "r_v"} and res[0][3]["visual"] is None
    # persisted: a fresh bank from the same folder gives the same answer
    again = PhraseBank(root=tmp_path / "bank").match_feats(q, k=1)
    assert again[0][0] == "p3" and again[0][2] == pytest.approx(res[0][2], abs=1e-3)


def test_protocol_cross_condition_on_synthetic():
    items = []
    for i in range(5):
        pr = seq(15, seed=200 + i)
        for j, cond in enumerate(("normal", "whisper", "mumbled")):
            items.append({"group": "xx", "phrase_id": f"p{i}", "text": str(i), "cond": cond,
                          "feats": make_feats(pr, 0.2 + 0.1 * j, seed=10 * i + j)})
    trials = P.make_trials(items)
    assert len(trials) == 5 * 9  # 6 single-condition directions + 3 leave-one-out, 5 queries each
    assert P.acc(P.ranks(trials, "audio_dtw"))["top1"] == 1.0
    p, _ = P.tune(trials)
    assert p.w_max == 0.0  # no visual -> nothing to weight
