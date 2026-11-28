"""Degrade clean synthetic clips into whispered / slurred / noisy-ward variants.

SYNTHETIC DATA (see data/synthetic/README.md): these are signal-processing
simulations of damaged speech applied to TTS output, NOT real patient speech.
Never use for headline metrics.

Run (main venv):  py -3.11 -m uv run python scripts/synth_degrade.py [--workers 8]

Every clean clip gets one variant per condition.  The severity of each
(sentence, condition) pair is drawn mild/moderate/severe in equal shares per
language (synth_common.assign_severities), parameters are randomised inside the
severity band with a per-clip deterministic RNG, and saved in a sidecar
{condition}/{lang}/{id}.json.  Resumable: finished clips are skipped.

Conditions
----------
whisper  Whisper simulation by LPC resynthesis.
  1. Pre-emphasis (0.97), frame-wise LPC (order 16-20 random, 25 ms Hann frames,
     10 ms hop; autocorrelation method, so the filter is stable).
  2. For each frame, drive the all-pole vocal-tract filter 1/A(z) with WHITE
     noise whose std is the analysis residual (so voicing and pitch are gone but
     the spectral envelope and the loudness contour survive).
  3. Overlap-add with the analysis window (power-normalised), de-emphasis,
     overall RMS matched to the source.
  4. High-pass 4th-order Butterworth at 200-300 Hz (whispers carry little low
     energy), level drop (mild -6..-9, moderate -9..-14, severe -14..-18 dB),
     optional low-level noise floor (breath/room) with probability and level
     depending on severity.
slurred  Dysarthria-like smearing.
  1. Time-stretch (librosa phase vocoder): rate mild 0.88-0.92, moderate
     0.75-0.85, severe 0.62-0.70 (capped so the clip stays <= 29.5 s).
  2. One STFT pass (n_fft 512, hop 128):
     a. formant smearing: cepstral spectral envelope (lifter 30) is blended with
        a much smoother envelope (lifter mild 20, moderate 14, severe 8; blend
        0.4/0.6/0.85) so formant peaks blur;
     b. vowel-space compression: the blended envelope is warped in frequency
        around 1.5 kHz (factor 1.05/1.12/1.22) so formants drift toward the
        centre; the correction gain is clipped to +-12 dB and applied to the
        original magnitude (phase untouched);
     c. consonant smearing: magnitudes above 2 kHz are smoothed over time
        (3/5/9 frames = 24/40/72 ms) and attenuated 1.5/3/5 dB, which softens
        bursts and fricative onsets.
  3. Low-pass (6th-order Butterworth): mild 3.5-4.0 kHz, moderate 2.8-3.4 kHz,
     severe 1.8-2.4 kHz.
  4. Loudness reduction: mild -3..-5, moderate -5..-8, severe -8..-12 dB.
  Pitch flattening: NOT applied (optional in the brief; pyin is too slow).
noisy    Noisy ward.
  Real DEMAND noise (OHALLWAY, PCAFETER, OOFFICE, OMEETING; random environment,
  channel and offset).  Each noise file is split in time (train 0-70 %, dev
  70-85 %, test 85-100 %) so noise windows never leak between splits.  SNR vs the
  active-speech RMS: mild 15-20 dB, moderate 5-10 dB, severe 0-5 dB.  With
  probability 0.3 (0.4 severe) 1-3 short monitor-style beeps (synthetic tone,
  0.12-0.25 s, 800-1400 Hz) are added 5-20 dB below the speech.

All outputs: 16 kHz mono PCM_16, <= 30 s, peak-normalised to <= -1 dBFS only if
the result would clip (the intended level drop is otherwise preserved).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.linalg import solve_toeplitz
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_common import (  # noqa: E402
    CONDITIONS, LANGS, SR, SYN, assign_severities, assign_splits, clean_path,
    clip_rng, cond_path, load_all_sentences,
)

DEMAND_ZIPS = SYN / "noise" / "demand"
DEMAND_DIR = SYN / "noise" / "demand_extracted"
ENVS = ("OHALLWAY", "PCAFETER", "OOFFICE", "OMEETING")
PEAK_LIMIT = 10 ** (-1 / 20)  # -1 dBFS
SPLIT_REGION = {"train": (0.0, 0.70), "dev": (0.70, 0.85), "test": (0.85, 1.0)}


def db(x: float) -> float:
    return 10 ** (x / 20)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def active_rms(x: np.ndarray, frame: int = 320, range_db: float = 25.0) -> float:
    """RMS over frames within range_db of the loudest frame (ignores pauses)."""
    n = len(x) // frame
    if n == 0:
        return rms(x)
    fr = x[: n * frame].reshape(n, frame)
    e = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-12)
    keep = e >= e.max() * db(-range_db)
    return float(np.sqrt(np.mean(e[keep] ** 2)))


def band(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


# --------------------------------------------------------------------------- whisper
WHISPER_BANDS = {
    "mild": dict(drop=(6, 9), floor_p=0.3, floor_snr=(25, 40)),
    "moderate": dict(drop=(9, 14), floor_p=0.5, floor_snr=(20, 30)),
    "severe": dict(drop=(14, 18), floor_p=0.7, floor_snr=(12, 22)),
}


def lpc_whisper(x: np.ndarray, order: int, rng: np.random.Generator) -> np.ndarray:
    n_win, hop = 400, 160  # 25 ms / 10 ms at 16 kHz
    win = signal.get_window("hann", n_win)
    wsum = float(np.sum(win**2))
    xe = signal.lfilter([1, -0.97], [1], x)  # pre-emphasis
    xp = np.concatenate([np.zeros(n_win // 2), xe, np.zeros(n_win)])
    n_frames = 1 + (len(xp) - n_win) // hop
    out = np.zeros(len(xp))
    norm = np.zeros(len(xp))
    for i in range(n_frames):
        s = i * hop
        seg = xp[s : s + n_win] * win
        spec = np.fft.rfft(seg, 2 * n_win)
        r = np.fft.irfft(np.abs(spec) ** 2)[: order + 1]
        norm[s : s + n_win] += win**2
        if r[0] < 1e-9:
            continue
        r[0] *= 1.0001  # white-noise correction for conditioning
        a = solve_toeplitz(r[:order], -r[1 : order + 1])
        A = np.concatenate([[1.0], a])
        err = max(float(r[0] + np.dot(a, r[1 : order + 1])), 1e-12)
        sigma = np.sqrt(err / wsum)
        y = signal.lfilter([1.0], A, rng.standard_normal(n_win) * sigma)
        out[s : s + n_win] += y * win
    out = out / np.sqrt(np.maximum(norm, 1e-3))
    out = signal.lfilter([1], [1, -0.97], out)  # de-emphasis
    out = out[n_win // 2 : n_win // 2 + len(x)]
    return out * (rms(x) / rms(out))


def degrade_whisper(x, sev, rng):
    b = WHISPER_BANDS[sev]
    order = int(rng.integers(16, 21))
    hp = band(rng, (200, 300))
    drop = band(rng, b["drop"])
    y = lpc_whisper(x, order, rng)
    sos = signal.butter(4, hp, btype="highpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, y)
    y = y * db(-drop)
    params = {"lpc_order": order, "frame_ms": 25, "hop_ms": 10, "highpass_hz": round(hp, 1),
              "level_drop_db": round(-drop, 2)}
    if rng.random() < b["floor_p"]:
        snr = band(rng, b["floor_snr"])
        nz = signal.lfilter([1], [1, -0.9], rng.standard_normal(len(y)))  # pinkish/low-passed
        nz = nz / rms(nz) * active_rms(y) * db(-snr)
        y = y + nz
        params["noise_floor_snr_db"] = round(snr, 2)
    else:
        params["noise_floor_snr_db"] = None
    return y, params


# --------------------------------------------------------------------------- slurred
SLURRED_BANDS = {
    "mild": dict(rate=(0.88, 0.92), lift=20, blend=0.4, warp=1.05, tsm=3, hf_att=1.5, lp=(3500, 4000), loud=(3, 5)),
    "moderate": dict(rate=(0.75, 0.85), lift=14, blend=0.6, warp=1.12, tsm=5, hf_att=3.0, lp=(2800, 3400), loud=(5, 8)),
    "severe": dict(rate=(0.62, 0.70), lift=8, blend=0.85, warp=1.22, tsm=9, hf_att=5.0, lp=(1800, 2400), loud=(8, 12)),
}


def _cep_envelope(logm: np.ndarray, q: int) -> np.ndarray:
    """Cepstrally smoothed log-magnitude envelope along axis 0 (freq)."""
    cep = np.fft.irfft(logm, axis=0)
    n = cep.shape[0]
    lift = np.zeros(n)
    lift[: q + 1] = 1.0
    lift[n - q :] = 1.0
    return np.fft.rfft(cep * lift[:, None], axis=0).real


def smear_spectrum(x: np.ndarray, b: dict) -> np.ndarray:
    n_fft, hop = 512, 128
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop, window="hann")
    mag, ph = np.abs(S), np.angle(S)
    logm = np.log(mag + 1e-6)
    env0 = _cep_envelope(logm, 30)
    env_s = _cep_envelope(logm, b["lift"])
    env_b = (1 - b["blend"]) * env0 + b["blend"] * env_s
    # vowel-space compression: formants drift toward 1.5 kHz
    nb = mag.shape[0]
    f = np.arange(nb) * SR / n_fft
    src = np.clip((1500 + (f - 1500) * b["warp"]) / (SR / n_fft), 0, nb - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, nb - 1)
    fr = (src - i0)[:, None]
    env_w = env_b[i0] * (1 - fr) + env_b[i1] * fr
    gain = np.clip(env_w - env0, -np.log(4), np.log(4))
    mag2 = mag * np.exp(gain)
    # consonant smearing above 2 kHz
    k = int(2000 / (SR / n_fft))
    mag2[k:] = uniform_filter1d(mag2[k:], size=b["tsm"], axis=1, mode="nearest") * db(-b["hf_att"])
    y = librosa.istft(mag2 * np.exp(1j * ph), hop_length=hop, window="hann", length=len(x))
    return y


def degrade_slurred(x, sev, rng):
    b = SLURRED_BANDS[sev]
    rate = band(rng, b["rate"])
    dur = len(x) / SR
    rate_used = max(rate, dur / 29.5)  # keep result <= 29.5 s
    y = librosa.effects.time_stretch(x, rate=rate_used)
    y = smear_spectrum(y, b)
    lp = band(rng, b["lp"])
    sos = signal.butter(6, lp, btype="lowpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, y)
    loud = band(rng, b["loud"])
    y = y * db(-loud)
    params = {"time_stretch_rate": round(rate_used, 3), "rate_capped": bool(rate_used > rate + 1e-9),
              "formant_blend": b["blend"], "envelope_lifter": b["lift"], "vowel_warp": b["warp"],
              "hf_smooth_frames": b["tsm"], "hf_attenuation_db": b["hf_att"],
              "lowpass_hz": round(lp, 1), "level_drop_db": round(-loud, 2), "pitch_flattening": False}
    return y, params


# --------------------------------------------------------------------------- noisy
NOISY_BANDS = {
    "mild": dict(snr=(15, 20), ev_p=0.3),
    "moderate": dict(snr=(5, 10), ev_p=0.3),
    "severe": dict(snr=(0, 5), ev_p=0.4),
}

_NOISE_FILES: dict[str, list[Path]] = {}


def prepare_noise() -> None:
    """Extract only chNN.wav members of the DEMAND 16 kHz zips (safe names only)."""
    for env in ENVS:
        zp = DEMAND_ZIPS / f"{env}_16k.zip"
        out = DEMAND_DIR / env
        out.mkdir(parents=True, exist_ok=True)
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                name = Path(info.filename).name
                if info.is_dir() or not (name.startswith("ch") and name.endswith(".wav")):
                    continue
                dst = out / name
                if dst.exists() and dst.stat().st_size == info.file_size:
                    continue
                with z.open(info) as src, open(dst, "wb") as fh:
                    while chunk := src.read(1 << 20):
                        fh.write(chunk)


def noise_files() -> dict[str, list[Path]]:
    if not _NOISE_FILES:
        for env in ENVS:
            fs = sorted((DEMAND_DIR / env).glob("ch*.wav"))
            if fs:
                _NOISE_FILES[env] = fs
    return _NOISE_FILES


def noise_segment(n: int, split: str, rng) -> tuple[np.ndarray, dict]:
    nf = noise_files()
    env = sorted(nf)[int(rng.integers(len(nf)))]
    path = nf[env][int(rng.integers(len(nf[env])))]
    total = sf.info(path).frames
    lo, hi = SPLIT_REGION[split]
    r0, r1 = int(total * lo), int(total * hi)
    off = int(rng.integers(r0, max(r0 + 1, r1 - n)))
    seg, sr = sf.read(path, start=off, frames=n, dtype="float32", always_2d=False)
    assert sr == SR
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)), mode="wrap")
    seg = seg - seg.mean()
    return seg, {"noise_env": env, "noise_channel": path.stem, "noise_offset_s": round(off / SR, 2)}


def degrade_noisy(x, sev, rng, split):
    b = NOISY_BANDS[sev]
    snr = band(rng, b["snr"])
    seg, nparams = noise_segment(len(x), split, rng)
    sp = active_rms(x)
    y = x + seg / rms(seg) * sp * db(-snr)
    params = {"snr_db": round(snr, 2), **nparams, "events": []}
    if rng.random() < b["ev_p"]:
        for _ in range(int(rng.integers(1, 4))):
            f0 = band(rng, (800, 1400))
            d = band(rng, (0.12, 0.25))
            t = np.arange(int(d * SR)) / SR
            beep = np.sin(2 * np.pi * f0 * t) * np.minimum(1, np.minimum(t, d - t) / 0.005)
            lev = band(rng, (5, 20))
            start = int(rng.integers(0, max(1, len(y) - len(beep))))
            y[start : start + len(beep)] += beep[: len(y) - start] * sp * db(-lev)
            params["events"].append({"type": "beep", "hz": round(f0), "dur_s": round(d, 2),
                                     "start_s": round(start / SR, 2), "db_below_speech": round(lev, 1)})
    return y, params


# --------------------------------------------------------------------------- driver
def finalize(y: np.ndarray) -> tuple[np.ndarray, bool]:
    y = np.nan_to_num(y.astype(np.float32))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > PEAK_LIMIT:
        return y * (PEAK_LIMIT / peak), True
    return y, False


def process(job):
    lang, sid, cond, sev, split = job
    out = cond_path(cond, lang, sid)
    side = out.with_suffix(".json")
    if out.exists() and side.exists():
        return job, "skip", None
    try:
        x, sr = sf.read(clean_path(lang, sid), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        rng = clip_rng(sid, cond)
        if cond == "whisper":
            y, params = degrade_whisper(x, sev, rng)
        elif cond == "slurred":
            y, params = degrade_slurred(x, sev, rng)
        else:
            y, params = degrade_noisy(x, sev, rng, split)
        y, normed = finalize(y)
        if len(y) / SR > 30:
            y = y[: 30 * SR]
        params["peak_normalised"] = normed
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, y, SR, subtype="PCM_16")
        side.write_text(json.dumps({"severity": sev, "params": params}), encoding="utf-8")
        return job, "ok", None
    except Exception as e:  # noqa: BLE001
        return job, "fail", f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--langs", nargs="*", default=list(LANGS))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--limit", type=int, default=0, help="only first N sentences per language (testing)")
    args = ap.parse_args()

    prepare_noise()
    sents = load_all_sentences()
    splits = assign_splits(sents)
    sevs = assign_severities(sents)
    jobs = []
    for lang in args.langs:
        rows = sents[lang][: args.limit or None]
        for r in rows:
            if not clean_path(lang, r["id"]).exists():
                continue
            for cond in args.conditions:
                jobs.append((lang, r["id"], cond, sevs[(r["id"], cond)], splits[r["id"]]))
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "fail": 0}
    log = (SYN / "degrade_failures.log").open("a", encoding="utf-8")
    with Pool(args.workers) as pool:
        for i, (job, st, err) in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
            counts[st] += 1
            if st == "fail":
                log.write(f"{job}\t{err}\n")
                log.flush()
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {counts} {time.time()-t0:.0f}s", flush=True)
    print(f"done {counts} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
