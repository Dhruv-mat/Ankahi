"""M3 evaluation: XTTS v2 cloning of two PUBLIC test voices (not the user's voice).

For each test voice (en = LJSpeech, hi = FLEURS hi_in) synthesize 5 en (prompts.csv en 01-05)
and 5 hi (prompts.csv hi 06-10) sentences, then score with ECAPA cosine:
  own      = sim(synth, own reference)
  impostor = sim(synth, the other voice's reference)
  sanity   = sim(real ref A, real ref B)
plus warm TTS latency per sentence (first call per voice is a warm-up, not counted).

Outputs: data/tts_samples/<voice>_<lang>_<id>.wav, logs/tts_eval.json
Run: py -3.11 -m uv run python scripts/tts_eval.py
Prereq: scripts/tts_fetch_voices.py (creates refs + consent records).
"""

from __future__ import annotations

import csv
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ankahi import config, consent, tts  # noqa: E402
from ankahi.tts.similarity import similarity  # noqa: E402

PV = config.DATA / "public_voices"
OUT = config.DATA / "tts_samples"
LOG = ROOT / "logs" / "tts_eval.json"
VOICES = {"en_ljspeech": PV / "en_ljspeech.wav", "hi_fleurs": PV / "hi_fleurs.wav"}
PICK = {"en": ["01", "02", "03", "04", "05"], "hi": ["06", "07", "08", "09", "10"]}


def prompts() -> list[tuple[str, str, str]]:
    rows = list(csv.DictReader((ROOT / "eval" / "prompts.csv").open(encoding="utf-8")))
    return [(r["lang"], r["id"], r["text"]) for r in rows if r["id"] in PICK.get(r["lang"], [])]


def nvsmi_used_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def voice_for(user_id: str, ref: Path) -> str:
    """Reuse the user's registered voice if present, else register (requires stored consent)."""
    existing = consent.voices_of(user_id)
    if existing:
        return existing[0]
    rec = consent.get(user_id)
    meta = json.loads(ref.with_suffix(".json").read_text(encoding="utf-8"))
    return tts.register_voice(user_id, ref, meta.get("ref_text", ""), rec)


def mean(xs):
    return round(st.mean(xs), 4) if xs else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gpu_before = nvsmi_used_mb()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    vids = {name: voice_for(f"public_{name}", ref) for name, ref in VOICES.items()}
    load_register_s = round(time.perf_counter() - t0, 1)

    items, rows = prompts(), []
    for name, vid in vids.items():
        other = next(n for n in VOICES if n != name)
        tts.speak("Warm up.", "en", vid, seed=0)  # warm-up, not counted
        for i, (lang, pid, text) in enumerate(items):
            r = tts.speak(text, lang, vid, seed=i, verify_lang=True)  # language-ID check + retries
            y, sr = tts.decode_wav(r)
            path = OUT / f"{name}_{lang}_{pid}.wav"
            path.write_bytes(__import__("base64").b64decode(r.wav_b64))  # keeps synthetic INFO tags
            dur = len(y) / sr
            rows.append({
                "voice": name, "lang": lang, "id": pid, "text": text, "file": str(path.relative_to(ROOT)),
                "tts_ms": r.timing.ms, "audio_s": round(dur, 2), "rtf": round(r.timing.ms / 1000 / dur, 3),
                "sim_own": round(similarity(VOICES[name], (y, sr)), 4),
                "sim_impostor": round(similarity(VOICES[other], (y, sr)), 4),
                "synthetic": r.synthetic, "engine": r.engine,
            })
            print(json.dumps({k: rows[-1][k] for k in ("voice", "lang", "id", "tts_ms", "audio_s", "sim_own", "sim_impostor")}))

    summary = {}
    for name in VOICES:
        for lang in ("en", "hi", "all"):
            sel = [r for r in rows if r["voice"] == name and (lang == "all" or r["lang"] == lang)]
            summary[f"{name}/{lang}"] = {
                "n": len(sel),
                "sim_own_mean": mean([r["sim_own"] for r in sel]),
                "sim_impostor_mean": mean([r["sim_impostor"] for r in sel]),
                "tts_ms_mean": mean([r["tts_ms"] for r in sel]),
                "rtf_mean": mean([r["rtf"] for r in sel]),
            }
    lat = [r["tts_ms"] for r in rows]
    result = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "xtts_v2 (coqui-tts, weights CPML non-commercial)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "similarity_model": "speechbrain/spkrec-ecapa-voxceleb (cosine)",
        "voices": {n: {"voice_id": vids[n], "ref": str(p.relative_to(ROOT))} for n, p in VOICES.items()},
        "prompt_ids": PICK,
        "sanity_real_ref_vs_real_other": round(similarity(*VOICES.values()), 4),
        "sanity_ref_vs_itself": round(similarity(VOICES["en_ljspeech"], VOICES["en_ljspeech"]), 4),
        "overall": {
            "sim_own_mean": mean([r["sim_own"] for r in rows]),
            "sim_impostor_mean": mean([r["sim_impostor"] for r in rows]),
            "tts_ms_mean": mean(lat), "tts_ms_median": round(st.median(lat), 1), "tts_ms_max": max(lat),
            "rtf_mean": mean([r["rtf"] for r in rows]),
        },
        "summary": summary,
        "vram": {
            "torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "nvidia_smi_used_mb_before": gpu_before, "nvidia_smi_used_mb_after": nvsmi_used_mb(),
        },
        "load_and_register_s": load_register_s,
        "notes": "latency is warm, model load excluded; seeds fixed per sentence; similarity on 16 kHz resampled audio",
        "rows": rows,
    }
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sanity_real_ref_vs_real_other", "overall", "vram")}, indent=2))


if __name__ == "__main__":
    main()
