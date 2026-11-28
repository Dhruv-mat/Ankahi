"""Turn docs/results.json into deck-ready PNG charts in docs/charts/.

    py -3.11 -m uv run python scripts/charts.py

Reads only docs/results.json (written by eval/run_all.py). Sections that are
missing or empty are skipped with a note, so this works at every milestone.
Expected keys: meta, asr[] (per lang x condition: top1/oracle/corrected wer/cer),
torgo[] (speaker, base_wer, lora_wer, n_test), voice{own_mean, impostor_mean,
real_vs_real}, latency[] (stage, p50_ms, p95_ms).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results.json"
OUT = ROOT / "docs" / "charts"

# Validated categorical slots (light surface), fixed order: blue, orange, aqua.
SERIES = {"top-1": "#2a78d6", "best of 5 (oracle)": "#eb6834", "LLM-corrected": "#1baf7a"}
# Baseline chart: "ours" keeps slot-1 blue; new entities take the next unused slots (yellow, magenta).
BASELINES = {"ours (top-1)": ("#2a78d6", "top1"), "Whisper large-v3": ("#eda100", "whisper_large"),
             "Sarvam saaras:v4": ("#e87ba4", "sarvam")}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LANG_NAME = {"en": "English", "hi": "Hindi", "ta": "Tamil"}
# Synthetic conditions, then the real recordings' speaking styles (normal / whisper / slurred).
COND_ORDER = ["clean", "noisy_lowpass", "slow_slurred", "whisper", "severe", "normal", "slurred"]
COND_LABEL = {"clean": "clean", "noisy_lowpass": "noisy +\nlow-pass", "slow_slurred": "slow +\nslurred",
              "whisper": "whisper", "severe": "severe", "normal": "out loud", "slurred": "slurred"}


REAL_ORDER = ["normal", "whisper", "slurred"]
REAL_CAP = 150  # % WER/CER; repetition-loop outliers are hatched and labelled with their true value


def _order(key):
    return REAL_ORDER if key == "real_asr" else COND_ORDER


def _label(res, key):
    meta = res.get("meta") or {}
    return (meta.get("real") or {}).get("label", "") if key == "real_asr" else meta.get("label", "")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})


def _pct(v):
    return None if v is None else 100 * v


def _bars(ax, groups, series, width=0.26, fmt="{:.0f}", cap=None):
    """Grouped bars with a 2px-ish surface gap and a direct value label on every bar.
    With `cap`, bars above it are drawn to the cap (hatched) and labelled with the true value."""
    n = len(series)
    for i, (name, color, values) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        for x, v in zip(xs, values):
            if v is None:
                ax.text(x, 0, "n/a", ha="center", va="bottom", fontsize=7, color=MUTED)
                continue
            shown = min(v, cap) if cap else v
            ax.bar(x, shown, width * 0.92, color=color, edgecolor=SURFACE, linewidth=1.5,
                   hatch="///" if cap and v > cap else None)
            ax.text(x, shown, fmt.format(v) + ("↑" if cap and v > cap else ""), ha="center", va="bottom",
                    fontsize=7, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def _legend(fig, names):
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[n]) for n in names]
    fig.legend(handles, names, loc="upper right", ncol=len(names), frameon=False, fontsize=9)


def chart_asr(res, metric, key="asr"):
    rows = res.get(key) or []
    langs = [lg for lg in ("en", "hi", "ta") if any(r["lang"] == lg for r in rows)]
    if not langs:
        return None
    has_corr = any(r.get(f"corrected_{metric}") is not None for r in rows)
    names = ["top-1", "best of 5 (oracle)"] + (["LLM-corrected"] if has_corr else [])
    keys = {"top-1": "top1", "best of 5 (oracle)": "oracle", "LLM-corrected": "corrected"}
    fig, axes = plt.subplots(1, len(langs), figsize=(4.2 * len(langs), 3.8), sharey=True, squeeze=False)
    for ax, lg in zip(axes[0], langs):
        by = {r["condition"]: r for r in rows if r["lang"] == lg}
        conds = [c for c in _order(key) if c in by]
        series = [(n, SERIES[n], [_pct(by[c].get(f"{keys[n]}_{metric}")) for c in conds]) for n in names]
        _bars(ax, [COND_LABEL[c] for c in conds], series, cap=REAL_CAP if key == "real_asr" else None)
        n_clips = sum(by[c]["n"] for c in conds)
        ax.set_title(f"{LANG_NAME[lg]}  (n={n_clips} clips)", fontsize=10, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8)
    axes[0][0].set_ylabel(f"{metric.upper()} (%), lower is better")
    _legend(fig, names)
    label = _label(res, key)
    title = "top-1 vs best-of-5" + (" vs LLM-corrected" if has_corr else " (LLM-corrected pending)")
    fig.suptitle(f"ASR {metric.upper()}: {title}", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.005, label, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return fig


def chart_torgo(res):
    rows = res.get("torgo") or []
    if not rows:
        return None
    # Raw base Whisper loops on short dysarthric words (WER in the thousands of %), so the
    # fair baseline is base + a simple length/loop guard (base_guard_wer) when available.
    guarded = all(r.get("base_guard_wer") is not None for r in rows)
    base_key = "base_guard_wer" if guarded else "base_wer"
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    spk = [f"{r['speaker']}\n{r.get('severity', '')}, {r.get('train_minutes', 0):.0f} min\n"
           f"n={r.get('n_test_unseen', r.get('n_test', '?'))}" for r in rows]
    _bars(ax, spk, [("base", SERIES["top-1"], [_pct(r.get(base_key)) for r in rows]),
                    ("LoRA", SERIES["best of 5 (oracle)"], [_pct(r.get("lora_wer")) for r in rows])], width=0.34)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SERIES["top-1"], SERIES["best of 5 (oracle)"])]
    base_label = "base Whisper + loop guard" if guarded else "base Whisper"
    fig.legend(handles, [base_label, "+ personal LoRA adapter"], loc="upper left", bbox_to_anchor=(0.005, 0.93),
               ncol=2, frameon=False, fontsize=9)
    ax.set_ylabel("WER (%), never-seen prompts")
    ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("TORGO dysarthric speakers: personalisation", x=0.01, ha="left", fontsize=12)
    if guarded:
        seen = {}
        for r in rows:
            seen.setdefault(r.get("source_speaker", r["speaker"]), r.get("base_wer"))
        raw = ", ".join(f"{k} {100 * v:.0f}%" for k, v in seen.items() if v is not None)
        fig.text(0.01, 0.01, f"Test prompts never seen in training. Unguarded base WER: {raw} (repetition loops).",
                 fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    return fig


def chart_baselines(res, metric="wer", key="asr"):
    rows = [r for r in (res.get(key) or []) if r["lang"] in ("hi", "en")]
    if not any(r.get(f"sarvam_{metric}") is not None for r in rows):
        return None
    langs = [lg for lg in ("hi", "en") if any(r["lang"] == lg for r in rows)]
    fig, axes = plt.subplots(1, len(langs), figsize=(4.8 * len(langs), 3.9), sharey=True, squeeze=False)
    used = []
    for ax, lg in zip(axes[0], langs):
        by = {r["condition"]: r for r in rows if r["lang"] == lg}
        conds = [c for c in _order(key) if c in by]
        series = []
        for name, (color, field) in BASELINES.items():
            vals = [_pct(by[c].get(f"{field}_{metric}")) for c in conds]
            if all(v is None for v in vals):
                continue  # e.g. Whisper large-v3 baseline only exists for Hindi
            series.append((name, color, vals))
            if name not in used:
                used.append(name)
        _bars(ax, [COND_LABEL[c] for c in conds], series, width=0.26, cap=REAL_CAP if key == "real_asr" else None)
        model = by[conds[0]].get("model_ids", [""])[0] if conds else ""
        ax.set_title(f"{LANG_NAME[lg]}  (n={sum(by[c]['n'] for c in conds)}; ours = {model.split('/')[-1]})",
                     fontsize=9.5, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8)
    axes[0][0].set_ylabel(f"{metric.upper()} (%), lower is better")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BASELINES[n][0]) for n in used]
    fig.legend(handles, used, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=len(used), frameon=False, fontsize=9)
    fig.suptitle(f"ASR {metric.upper()} vs baselines (top-1)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, _label(res, key), fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    return fig


def chart_voice(res):
    v = res.get("voice") or {}
    pairs = [("synthetic vs\nown reference", v.get("own_mean")), ("synthetic vs\nother speaker", v.get("impostor_mean")),
             ("two real\nspeakers", v.get("real_vs_real"))]
    pairs = [(k, val) for k, val in pairs if val is not None]
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.4))
    _bars(ax, [k for k, _ in pairs], [("similarity", SERIES["top-1"], [val for _, val in pairs])], width=0.5, fmt="{:.2f}")
    ax.set_ylabel("ECAPA cosine similarity")
    ax.set_ylim(0, 1)
    fig.suptitle("Cloned voice: speaker similarity", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def chart_latency(res):
    rows = res.get("latency") or []
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(rows) + 1.6))
    stages = [r["stage"] for r in rows][::-1]
    p50 = [r["p50_ms"] / 1000 for r in rows][::-1]
    ax.barh(stages, p50, color=SERIES["top-1"], edgecolor=SURFACE, height=0.6)
    for y, val in enumerate(p50):
        ax.text(val, y, f" {val:.2f} s", va="center", fontsize=8, color=INK2)
    ax.axvline(3.0, color=MUTED, linewidth=1, linestyle="--")
    ax.text(3.0, len(rows) - 0.4, " 3 s budget", fontsize=8, color=MUTED, va="center")
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("seconds (median)")
    fig.suptitle("Latency per stage", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def main():
    if not RESULTS.exists():
        raise SystemExit(f"{RESULTS} not found; run `python -m eval.run_all` first")
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {"asr_wer": lambda: chart_asr(res, "wer"), "asr_cer": lambda: chart_asr(res, "cer"),
              "asr_baselines_wer": lambda: chart_baselines(res, "wer"),
              "asr_baselines_cer": lambda: chart_baselines(res, "cer"),
              "real_asr_wer": lambda: chart_asr(res, "wer", "real_asr"),
              "real_asr_cer": lambda: chart_asr(res, "cer", "real_asr"),
              "real_baselines_wer": lambda: chart_baselines(res, "wer", "real_asr"),
              "real_baselines_cer": lambda: chart_baselines(res, "cer", "real_asr"),
              "torgo_lora": lambda: chart_torgo(res), "voice_similarity": lambda: chart_voice(res),
              "latency": lambda: chart_latency(res)}
    for name, make in charts.items():
        fig = make()
        if fig is None:
            print(f"skip {name}: no data in results.json yet")
            continue
        path = OUT / f"{name}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
