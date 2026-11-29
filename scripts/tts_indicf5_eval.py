"""IndicF5 Tamil cloning smoke test + speaker similarity, end to end through ankahi.tts (worker in .venv-indicf5).

Uses PUBLIC voices only (FLEURS ta_in, CC-BY-4.0; ids in data/public_voices/ta_fleurs_*.json), never the user's voice.
Synthesizes prompts.csv ta 01, 03, 09 cloned from ta_fleurs_ref.wav + its exact transcript, then reports:
  load time (cold worker start + model load), warm synth time per sentence, RTF, peak VRAM (worker torch allocator),
  ECAPA similarity (ankahi.tts.similarity): synth vs own ref, vs a different FLEURS ta female (same-gender impostor),
  vs a FLEURS ta male (cross-gender impostor), and the real-vs-real baselines.
Outputs: data/tts_samples/ta_<id>.wav (tagged SYNTHETIC), logs/tts_indicf5_eval.json

Run (main venv): py -3.11 -m uv run python scripts/tts_indicf5_eval.py
Prereq: scripts/tts_fetch_ta_voices.py and .venv-indicf5 (docs/voice-notes.md).
"""

from __future__ import annotations

import base64
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi import config, consent, tts  # noqa: E402
from ankahi.tts import indicf5  # noqa: E402
from ankahi.tts.similarity import similarity  # noqa: E402

PV = config.DATA / "public_voices"
OUT = config.DATA / "tts_samples"
LOG = ROOT / "logs" / "tts_indicf5_eval.json"
PICK = ["01", "03", "09"]
WARMUP_ID = "02"


def ta_prompts() -> dict[str, str]:
    with (ROOT / "eval" / "prompts.csv").open(encoding="utf-8", newline="") as f:
        return {r["id"]: r["text"] for r in csv.DictReader(f) if r["lang"] == "ta"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PV / "ta_fleurs_ref.json").read_text(encoding="utf-8"))
    imp = {k: PV / f"ta_fleurs_imp_{k}.wav" for k in ("f", "m")}
    ref = PV / "ta_fleurs_ref.wav"
    texts = ta_prompts()
    peaks: list[float] = []

    rec = consent.grant("public_ta_fleurs_ref", f"FLEURS ta_in speaker ({meta['fleurs_audio_file']})", False, "test voice, public licence",
                        consent_given_by="voice_owner", relationship="public dataset speaker (CC-BY / public-domain licence)")
    vid = tts.register_voice("public_ta_fleurs_ref", ref, meta["ref_text"], rec, for_langs=("ta",))

    # cold start: subprocess spawn + model load
    tts.unload()
    client = tts._get_engine("indicf5")
    t0 = time.perf_counter()
    info = client.ensure_loaded()
    load_s = time.perf_counter() - t0
    print(f"load (cold worker + model): {load_s:.1f} s  worker-reported {info.get('load_ms')} ms on {info.get('device')}")

    def run(pid: str, save: bool) -> dict:
        t0 = time.perf_counter()
        r = tts.speak(texts[pid], "ta", vid)
        wall = (time.perf_counter() - t0) * 1000
        y, sr = tts.decode_wav(r)
        peaks.append(tts.last_worker_info.get("peak_vram_mb") or 0.0)
        assert r.synthetic is True and r.engine == "indicf5"
        if save:
            (OUT / f"ta_{pid}.wav").write_bytes(base64.b64decode(r.wav_b64))
        return {"id": pid, "text": texts[pid], "synth_ms": r.timing.ms, "wall_ms": round(wall, 1), "audio_s": round(len(y) / sr, 2),
                "rtf": round(r.timing.ms / 1000 / (len(y) / sr), 3), "y": (y, sr)}

    warm = run(WARMUP_ID, save=False)
    print(f"warm-up (first synth after load, not counted): {warm['synth_ms']} ms for {warm['audio_s']} s audio")
    rows = [run(p, save=True) for p in PICK]
    peak_mb = max(peaks)  # worker resets the CUDA peak counter per synth; max over warm-up + our runs

    sims = []
    for r in rows:
        y = r.pop("y")
        r["sim_own"] = round(similarity(ref, y), 3)
        r["sim_impostor_female"] = round(similarity(imp["f"], y), 3)
        r["sim_impostor_male"] = round(similarity(imp["m"], y), 3)
        sims.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "text"}))
    warm.pop("y")

    out = {
        "engine": "indicf5 (ai4bharat/IndicF5, worker in .venv-indicf5)",
        "reference": {"source": "Google FLEURS ta_in test, CC-BY-4.0", **{k: meta[k] for k in ("fleurs_sentence_id", "fleurs_audio_file", "gender", "duration_s")}},
        "n_sentences": len(rows),
        "load_cold_s": round(load_s, 1), "device": info.get("device"),
        "warmup": warm,
        "warm_synth_ms_mean": round(st.mean(r["synth_ms"] for r in rows), 1),
        "rtf_mean": round(st.mean(r["rtf"] for r in rows), 3),
        "peak_vram_mb_torch_allocated": peak_mb,
        "sim_own_mean": round(st.mean(r["sim_own"] for r in rows), 3),
        "sim_impostor_female_mean": round(st.mean(r["sim_impostor_female"] for r in rows), 3),
        "sim_impostor_male_mean": round(st.mean(r["sim_impostor_male"] for r in rows), 3),
        "real_vs_real_baseline": {
            "ref_vs_imp_female": round(similarity(ref, imp["f"]), 3),
            "ref_vs_imp_male": round(similarity(ref, imp["m"]), 3),
        },
        "rows": sims,
        "note": "n=3 sentences, one public reference voice. Tamil intelligibility/naturalness NOT verified: needs a native-speaker listen.",
    }
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "warmup")}, ensure_ascii=False))

    tts.revoke_voice(vid)  # exercises revocation; the public record is re-granted on the next run
    assert not (consent.VOICES_DIR / vid).exists()
    tts.unload()


if __name__ == "__main__":
    main()
