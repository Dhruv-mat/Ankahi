# Phrase-bank matching (ankahi/match/)

Query-by-example against a personal phrase bank, after Apple's "Latent Phrase Matching" (Lea et al. 2023,
arXiv:2306.05446). The user says one of their enrolled phrases in any style, and we return the top-k phrases.

## Method
- **Audio:** `microsoft/wavlm-base-plus` (MIT), hidden layer 9. Runs on CPU because the GPU is shared.
  1. The clip is cut to the energy-VAD speech span.
  2. Frames are pooled 50 to 25 fps.
  3. **Non-speech frames are dropped**: 40 ms frame level must exceed max(floor + 7 dB, peak - 35 dB).
  4. Each utterance is mean-normalised (CMN).
- **Visual:** Auto-AVSR VSR encoder frames (T x 768, 25 fps), cut to the audio speech span, then CMN.
- **Scorers (per modality):**
  - (a) Cosine of mean-pooled embeddings, centred on the bank mean.
  - (b) Symmetric subsequence DTW. Distance is 1 - cos. Steps are (1,0), (1,1), (1,2) with free start and free end on the reference. Cost is normalised by path length and both directions are averaged.
  - A phrase's score is the max over its enrolled examples.
- **Fusion:** scores are z-normalised over the bank's phrases, then combined.
  - Formula: `fused = (1-w_v) z_audio + w_v z_visual`, with `w_v = w_max * sigmoid(slope*(q0 - q_a)) * clip(r_v/0.5)`.
  - q_a is an audio-quality score in [0,1]. It averages these cues:
    - SNR: frame level, 95th minus 10th percentile.
    - Voicing fraction: autocorrelation at 60-400 Hz. Whispered speech scores about 0.
    - ASR score (optional): ASR avg-logprob x (1 - no_speech_prob), when available.
  - r_v is the fraction of frames with the mouth in frame (worker stat `mouth_in_frame_rate`).
  - Tuned parameters: w_max, slope, q0 and the scorer per modality. They are tuned by grid search on (top-1, MRR), with leave-one-query-condition-out CV.
- **API:** `ankahi.match.enroll(phrase_id, text, audio_path, video_path=None)` and `match(audio, sr, video_path=None, k=3)`.
  - `match` returns `[(phrase_id, text, score, {audio, visual, w_v, q_a, r_v, match_ms})]`.
  - The bank is stored in `data/phrasebank_index/` (gitignored).
  - If the AVSR worker is down, matching falls back to audio only.

## Pilot results (logs/match_pilot.json)
**Data:** the user's 60 existing clips, 1 speaker, 10 sentences x {normal, whisper\*, slurred\*} x {hi, en}. \* = simulated.

**Trials:** for each language, 9 cross-condition directions: enrol 1 condition and query another (6 directions), or enrol 2 and query the 3rd (3 directions). That gives 180 query trials. Chance is 10 % top-1 and 30 % top-3.

Top-1 / top-3 by query condition:

| scorer | all | normal | whisper | slurred |
|---|---|---|---|---|
| audio mean-pool | 0.23 / 0.43 | 0.17 / 0.27 | 0.25 / 0.48 | 0.27 / 0.53 |
| **audio DTW** | **0.73 / 0.84** | 0.80 / 0.85 | 0.63 / 0.82 | 0.75 / 0.85 |
| visual mean-pool | 0.21 / 0.49 | 0.20 / 0.52 | 0.32 / 0.63 | 0.12 / 0.33 |
| visual DTW | 0.13 / 0.36 | 0.20 / 0.40 | 0.12 / 0.42 | 0.08 / 0.27 |
| fused (CV) | 0.73 / 0.84 | 0.80 / 0.85 | 0.63 / 0.82 | 0.75 / 0.85 |
| fused, r_v ignored (CV) | 0.71 / 0.83 | 0.80 / 0.85 | 0.63 / 0.82 | 0.68 / 0.83 |

**Breakdowns for audio DTW:**
- By language: en 0.72 / 0.91, hi 0.73 / 0.77.
- By enrolment: 1 condition enrolled 0.68 / 0.80; 2 conditions enrolled 0.82 / 0.92. Enrolling more styles helps.

**What changed the numbers:**
- **Dropping non-speech frames** was the biggest gain: DTW top-1 went from 0.42 to 0.63 at layer 6.
- **Layer sweep** (DTW top-1, with masking and CMN): L3 0.51, L6 0.63, L9 0.73, L12 0.70.
  - Layer 9 was **chosen on this pilot**, so this is optimistic selection on n = 180 correlated trials.
  - Normalisation sweep at L9: CMN 0.73 > none 0.63 > CMVN 0.65.

**Visual is weak, and that is a data problem.** In the existing videos the mouth is cropped out: it is in frame for 0-9 % of frames (hi 0 %, en normal 8.8 %). As a result:
- Visual DTW is at chance.
- Reliability gating keeps w_v close to 0 (mean 0.007, max 0.15), so fused equals audio.
- Without gating (r_v ignored), visual costs 2 points of top-1.
- The visual pipeline was not tuned on these clips.

**Fusion parameters (tuned on all trials):** w_max 0.6, slope 16, q0 0.8, audio scorer DTW, visual scorer mean. These are the defaults in `bank.DEFAULT_PARAMS`.
- On this data the parameters are under-identified because visual is never reliable.
- Re-tune on the real phrase bank with `scripts/match_eval.py --save-params`.

**Mean q_a by condition:** normal 0.94, slurred 0.81, whisper 0.57. Removing the ASR cue gives the same CV result.

**Latency** (CPU, Ryzen 9):
- 30-phrase bank with 60 examples: match takes 99 ms median, 114 ms p95, excluding feature extraction.
- Smoke test of `match()` on a 10-phrase bank: about 220 ms end to end, including WavLM on CPU.

## Real phrase bank
Run `PYTHONIOENCODING=utf-8 py -3.11 -m uv run python scripts/match_eval.py [--save-params] [--no-visual]`.
- **Input:** reads `eval/phrasebank_manifest.csv`, or scans `data/phrasebank/{id}/{normal,whisper,mumbled}.wav`.
- **Visual features:** missing ones are extracted through the AVSR worker into `data/visual_feats/phrasebank/`.
- **Protocol:** the same cross-style protocol as the pilot.
- **Output:** writes `logs/match_eval.json`, including `quality_bins_top1` (accuracy vs q_a bins, data for a chart).
