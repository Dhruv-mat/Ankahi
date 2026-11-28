"""Deterministic simulated speech degradations for the SYNTHETIC eval set.

All functions take / return 16 kHz mono float32 numpy. Randomness comes only from
`seed_for(clip_id, condition)`, so re-running produces identical audio.

Conditions (none of these is real impaired speech; they are crude proxies):
    clean          unchanged source audio
    noisy_lowpass  4th-order Butterworth low-pass 2.5 kHz + pink noise at 5 dB SNR
    slow_slurred   time-stretch 0.75x (librosa phase vocoder) + low-pass 1.8 kHz.
                   Crude dysarthria proxy: slower rate + reduced articulatory
                   precision (high-frequency loss). No pitch flattening (not done:
                   no clean, artefact-free method with the installed packages).
    whisper        simulated whisper: STFT, cepstral spectral envelope (liftered
                   below 1.25 ms, so harmonics/pitch are removed) multiplied by a
                   white-noise excitation with random phase; high-pass 300 Hz.
    severe         whisper + white noise at 10 dB SNR + time-stretch 0.85x.

SNR is computed against the power of the whole clip (incl. pauses), so effective
SNR during speech is somewhat better than the nominal value.
"""

from __future__ import annotations

import zlib

import librosa
import numpy as np
from scipy import signal

SR = 16000
CONDITIONS = ("clean", "noisy_lowpass", "slow_slurred", "whisper", "severe")
PEAK = 0.9


def seed_for(clip_id: str, condition: str) -> int:
    return zlib.crc32(f"{clip_id}|{condition}".encode("utf-8"))


def normalise(x: np.ndarray, peak: float = PEAK) -> np.ndarray:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 0 else x.astype(np.float32)


def butter(x: np.ndarray, cutoff: float, btype: str, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, cutoff, btype=btype, fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f power spectrum noise via FFT shaping."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spec.size, dtype=np.float64)
    f[0] = 1.0
    spec /= np.sqrt(f)
    spec[0] = 0.0
    out = np.fft.irfft(spec, n)
    return (out / (np.std(out) + 1e-12)).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, noise: np.ndarray) -> np.ndarray:
    ps = float(np.mean(x.astype(np.float64) ** 2))
    pn = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (x + scale * noise).astype(np.float32)


def stretch(x: np.ndarray, speed: float) -> np.ndarray:
    """speed < 1 = slower / longer."""
    return librosa.effects.time_stretch(x.astype(np.float32), rate=speed).astype(np.float32)


def whisperise(x: np.ndarray, rng: np.random.Generator, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    mag = np.abs(S)
    # cepstral spectral envelope: keep quefrencies < 1.25 ms (20 samples), well
    # below any pitch period (f0 < 800 Hz), so formants survive but harmonics
    # (voicing) are removed
    ceps = np.fft.irfft(np.log(mag + 1e-6), n=n_fft, axis=0)
    lifter = np.zeros(n_fft)
    lifter[:20] = 1.0
    lifter[-19:] = 1.0
    env = np.exp(np.fft.rfft(ceps * lifter[:, None], n=n_fft, axis=0).real)
    N = librosa.stft(white_noise(x.size, rng), n_fft=n_fft, hop_length=hop)
    N = N[:, : env.shape[1]]
    N = N / (np.abs(N) + 1e-8)  # unit-magnitude, random phase
    y = librosa.istft(env * N, hop_length=hop, length=x.size)
    y = butter(y.astype(np.float32), 300.0, "highpass")
    return normalise(y)


def apply(x: np.ndarray, condition: str, clip_id: str) -> np.ndarray:
    rng = np.random.default_rng(seed_for(clip_id, condition))
    x = x.astype(np.float32)
    if condition == "clean":
        return x
    if condition == "noisy_lowpass":
        y = butter(x, 2500.0, "lowpass")
        y = add_noise(y, 5.0, pink_noise(y.size, rng))
        return normalise(y)
    if condition == "slow_slurred":
        y = stretch(x, 0.75)
        y = butter(y, 1800.0, "lowpass")
        return normalise(y)
    if condition == "whisper":
        return whisperise(x, rng)
    if condition == "severe":
        y = whisperise(x, rng)
        y = add_noise(y, 10.0, white_noise(y.size, rng))
        y = stretch(y, 0.85)
        return normalise(y)
    raise ValueError(f"unknown condition {condition!r}")
