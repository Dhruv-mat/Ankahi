# Auto-AVSR (visual speech recognition) in WSL

Status 29 Nov 2026: working end to end (ROI crop, VSR encoder features, English n-best, worker + Windows client).
Important data finding at the bottom: the 60 recorded clips cut the mouth off at the bottom of the frame.

## What and where
- Paper: Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, Pantic, "Auto-AVSR", ICASSP 2023. Repo: github.com/mpc001/auto_avsr (commit 182b628).
- WSL2 Ubuntu-22.04, root home: `~/avsr/venv` (Python 3.10.12, created with uv because apt was unreachable), `~/avsr/auto_avsr` (clone), `~/avsr/models/` (weights, not in repo).
- Installed: torch 2.6.0+cu124, torchvision 0.21, pytorch-lightning, sentencepiece, av (PyAV, so no system ffmpeg is needed), scikit-image, `mediapipe==0.10.14` (pinned: auto_avsr's detector uses the legacy `mp.solutions.face_detection`, removed in newer releases), `opencv-contrib-python-headless<4.10` (no libGL in WSL), numpy<2, fastapi, uvicorn, gdown.
- Weights: `vsr_trlrs2lrs3vox2avsp_base.pth` (README model zoo, Google Drive id 1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_, 1.0 GB, md5 prefix 49f77 matches the README, LRS3 WER 20.3 %, trained on LRS2 + LRS3 + VoxCeleb2 + AVSpeech, 3291 h). Downloaded with `gdown <id>`.
- The tutorial demo clip URL (doc.ic.ac.uk) returns 404 now, so the public sample is separate (below).

## Licences
- auto_avsr code: Apache-2.0. MediaPipe: Apache-2.0.
- Weights: the README says "pre-trained models may have their own licenses or terms derived from the dataset used for training". The training sets are research-only (LRS2 is BBC, LRS3 is TED/TEDx, AVSpeech is YouTube, VoxCeleb2 is YouTube), so treat the weights as **research / non-commercial use only**. Disclose in the deck next to the XTTS CPML note. No weights are committed.
- Public validation sample: first 12 s starting at 4 s of "2015-09-05 President Obama's Weekly Address.webm" from Wikimedia Commons (White House, US federal work, Public domain). Kept in Temp only, not in the repo.

## Pipeline (ankahi/visual/wsl/core.py)
PyAV decode -> nearest-frame resample to 25 fps (LRS3 rate; the webcam clips are ~30 fps) -> MediaPipe face detection (full range, short range fallback; 4 keypoints) -> auto_avsr `VideoProcess` (similarity warp to the 20-words mean face, 96x96 mouth crop, interpolation of undetected frames) -> `VideoTransform` (centre crop 88, grayscale, normalise 0.421/0.165) -> conformer encoder output T x 768 -> hybrid CTC/attention beam search (beam 10, ctc_weight 0.1, top-5). The beam search runs on a CPU copy of the decoder: on the shared GPU it was far slower than the CPU (many tiny kernels, GPU at 99 % from the Vaani job). About 10 s per clip.

## Public sample result
12 s clip: 300 frames at 25 fps, face found in 55 % of frames (rest interpolated), VSR top-1 "HI EVERYBODY I HOPE MOST OF YOU ARE HERE TO COME FOR A LONG WEEKEND WITH FAMILY AND FRIENDS MAYBE SOME BARBECUES" (score -5.96), the true speech. 96x96 grayscale crop montage: `data/visual_feats/public_sample/roi_montage.png`.

## The 60 recorded clips (all simulated, one speaker)
Detection (any face found per frame): 94 to 98 % of frames for en, 92 to 96 % for hi, 0 clips without a face.
Mouth in frame (mouth-centre keypoint above 96 % of frame height): en normal 9 %, en whisper 1 %, en slurred 1 %, hi 0 %. 59 of 60 clips have the mouth mostly cut off (checked on one clip by eye: the crop shows nose and the upper lip edge, black below).
English VSR on 30 clips (10 per condition, 61 reference words each), WER top-1 / oracle of top-5: normal 246 % / 241 %, whisper 120 % / 120 %, slurred 195 % / 195 %. These numbers are not a measure of lip-reading quality: the lips are not visible, so the model hallucinates (repeated phrases). Re-record with the face framing guide (full mouth and chin in frame) before judging VSR or the encoder features. Features for the 60 clips exist and the pipeline is verified, but today they encode the nose and upper face, not lips.

## Files
- `data/visual_feats/{en,hi}/{normal,whisper,slurred}/NNN.npy` (T x 768 float32), `NNN_mean.npy` (768), `index.json` (per-clip ROI stats), `vsr_nbest.jsonl` (30 English clips, 5 hyps + scores), `summary.json`. Gitignored.
- Code: `ankahi/visual/wsl/core.py`, `ankahi/visual/wsl/worker.py` (FastAPI, `/health`, `/features`, `/vsr`), `ankahi/visual/avsr_client.py` (Windows, path translation, `AvsrUnavailable` when the worker is down), `scripts/avsr_worker.ps1` (start or `-Stop`, log `logs/avsr_worker.log`), `scripts/avsr_batch.py` (run in WSL), `tests/test_avsr_client.py`.
- Re-run: `powershell -File scripts/avsr_worker.ps1`; batch: `wsl -d Ubuntu-22.04 -u root -- bash -lc 'source ~/avsr/venv/bin/activate; cd /mnt/c/Users/admin/Documents/GitHub/Ankahi; python scripts/avsr_batch.py'`.
- The worker needs about 1 to 2 GB VRAM and up to 8 CPU threads (`AVSR_CPU_THREADS`).
