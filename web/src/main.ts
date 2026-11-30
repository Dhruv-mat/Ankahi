// Ankahi single page: Talk (hold-to-talk, candidates, sentence, voice), Voice and consent, Developer view.

import "./style.css";
import { Api, CLOUD_BASE, PRIMARY_BASE, type ConsentRecord, type Lang, type SpeakResult, type Timing, type UtteranceResponse } from "./api";
import { getVisualVadState, startVad, stopVad, cameraActive, cameraAvailable, videoStream, setLipCheck, beginActivity, endActivity } from "./vad";
import { MIN_TOTAL_S, RefRecorder, SAMPLE_SENTENCE } from "./voice-recorder";

const MAX_SECONDS = 30;
const HOLD_MS = 350; // a press shorter than this is a tap (toggle mode)
const PURPOSE = "speak on my behalf in Ankahi";
const RING_ARC = 471; // 270 degrees of r=100

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

let api = new Api(PRIMARY_BASE, "local");
let currentLang: Lang = "hi";
let recorder: MediaRecorder | null = null;
let stopTimer: number | undefined;
let lastResult: UtteranceResponse | null = null;
let candidates: string[] = [];
let picked = 0;
let offline = false;

const lang = () => currentLang;
const userId = () => $<HTMLInputElement>("user-id").value.trim() || "dhruv";
const vocab = () => $<HTMLInputElement>("vocab").value.split(",").map((s) => s.trim()).filter(Boolean);

// Static, trusted SVG snippets (never built from backend text).
const ICON = {
  ok: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  warn: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 4l9 16H3z M12 10v4 M12 17v.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  bad: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>',
  off: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M4 4l16 16M7 8H5v8h9M17 12l4-3v8" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  lips: '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M3 12c3-4 6-4 9-2 3-2 6-2 9 2-3 5-6 6-9 6s-6-1-9-6z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>',
};
function setChip(el: HTMLElement, kind: "ok" | "warn" | "bad" | "", icon: keyof typeof ICON | "", text: string) {
  el.className = `chip ${kind}`.trim();
  el.innerHTML = icon ? ICON[icon] : "";
  el.append(document.createTextNode(text));
}

function showError(msg: string) {
  // Server refusals carry a plain-language reason (rate limit, clip too long, desktop-only feature): show just that.
  const m = /"detail"\s*:\s*"([^"]+)"/.exec(msg);
  if (m) msg = m[1];
  const e = $("error");
  e.hidden = !msg;
  e.innerHTML = msg ? ICON.bad + " " : "";
  if (msg) e.append(document.createTextNode(msg));
}

// ---------------------------------------------------------------- per-user local state

const historyKey = () => `ankahi.history.${userId()}`;
const voiceKey = () => `ankahi.voice.${userId()}`;
const consentKey = () => `ankahi.consent.${userId()}`;

function getHistory(): string[] {
  try { return JSON.parse(localStorage.getItem(historyKey()) || "[]"); } catch { return []; }
}
function pushHistory(s: string) {
  localStorage.setItem(historyKey(), JSON.stringify([...getHistory(), s].slice(-10)));
}
function getVoiceId(): string | null { return localStorage.getItem(voiceKey()); }

let voiceLabel = "";
function voiceLabelKey() { return `ankahi.voicelabel.${userId()}`; }
async function loadVoiceLabel() {
  const vid = getVoiceId();
  voiceLabel = vid ? (localStorage.getItem(voiceLabelKey()) || "") : "";
  if (vid && !api.cloud && api.mode === "local") {
    try {
      const i = await api.voiceInfo(vid);
      voiceLabel = i.label || voiceLabel;  // keep the stored owner label when the server has none
      if (voiceLabel) localStorage.setItem(voiceLabelKey(), voiceLabel);
    } catch { /* keep cached label */ }
  }
  refreshVoiceUi();
}
function thirdParty(): boolean {
  try { return JSON.parse(localStorage.getItem(consentKey()) || "null")?.speaker_is_user === false; } catch { return false; }
}

function refreshVoiceUi() {
  const vid = getVoiceId();
  $("voice-label").textContent = vid && voiceLabel ? voiceLabel : "";
  $("voice-current").textContent = vid ? `Voice registered (${vid})` : "No voice registered yet";
  $<HTMLButtonElement>("revoke").disabled = !vid;
  $("rerecord").textContent = vid ? "Re-record reference" : "Record a reference";
  const dl = $("consent-view");
  dl.replaceChildren();
  let c: Partial<ConsentRecord> | null = null;
  try { c = JSON.parse(localStorage.getItem(consentKey()) || "null"); } catch { c = null; }
  const rows: [string, string][] = c && vid
    ? [["Whose voice", c.voice_owner_name ?? ""], ["Purpose", c.purpose ?? ""], ["Granted", c.granted_at ? new Date(c.granted_at).toLocaleString() : ""],
       ["Status", c.revoked_at ? "Revoked" : "Active"]]
    : [["Status", "No consent on record"]];
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    dl.append(dt, dd);
  }
  updateSpeakButton();
}

// ---------------------------------------------------------------- backend selection

let tryMode = false;
/** Public visitors: recognition, correction and speech in a public sample voice; no voice cloning or enrolment. */
function setTryMode(on: boolean, note: string) {
  tryMode = on;
  document.body.classList.toggle("try-mode", on);
  $("try-note").textContent = on ? note : "";
  $("try-note").hidden = !on;
  $<HTMLButtonElement>("rerecord").hidden = on;
  $<HTMLButtonElement>("revoke").hidden = on;
  if (on) $("voice-current").textContent = "Try mode: speech uses a public sample voice";
  updateSpeakButton();
}

async function selectBackend() {
  setChip($("mode-chip"), "", "", "Checking...");
  try {
    const local = new Api(PRIMARY_BASE, "local");
    const h = await local.health();
    api = new Api(PRIMARY_BASE, h.mode);
    offline = false;
    setModeUi(h.mode, h.mock);
    setTryMode(!!h.public, h.cloning_note || "Own-voice cloning is available after consented enrolment.");
  } catch {
    // Desktop unreachable: use the fallback backend in fallback mode.
    api = new Api(CLOUD_BASE, "fallback", true);
    offline = true;
    try {
      const h = await api.health();
      setModeUi("fallback", h.mock);
      setTryMode(true, "Own-voice cloning is available after consented enrolment.");
    } catch {
      setModeUi("fallback", false);
      // Never render backend URLs: they would expose the tunnel address.
      console.warn("no backend reachable");
      showError("No backend reachable (desktop offline and fallback unavailable).");
    }
  }
}

function setModeUi(mode: string, mock: boolean) {
  if (mode === "fallback") setChip($("mode-chip"), "warn", "warn", mock ? "Fallback (placeholder)" : "Fallback");
  else setChip($("mode-chip"), "ok", "ok", "Local");
  const b = $("banner");
  b.hidden = mode !== "fallback" && !mock;
  const parts: string[] = [];
  if (mode === "fallback") parts.push(offline ? "The Ankahi desktop is offline: cloud fallback with a stock voice, no cloning."
    : "Full mode needs a GPU (the Ankahi desktop). This is the no-GPU fallback: stock voice, no cloning.");
  if (mock) parts.push("Key not set: SARVAM_API_KEY is empty, so results are placeholders. Add it to .env to enable real speech services.");
  b.textContent = parts.join(" ");
  $("dev-meta").dataset.mode = mode;
}

// ---------------------------------------------------------------- level meter + vad indicator

let audioCtx: AudioContext | null = null;
let meterRaf = 0;
function startMeter(stream: MediaStream) {
  audioCtx = new AudioContext();
  const src = audioCtx.createMediaStreamSource(stream);
  const an = audioCtx.createAnalyser();
  an.fftSize = 1024;
  src.connect(an);
  const buf = new Float32Array(an.fftSize);
  const tick = () => {
    an.getFloatTimeDomainData(buf);
    let s = 0;
    for (const v of buf) s += v * v;
    setLevel(Math.min(1, Math.sqrt(s / buf.length) * 5));
    meterRaf = requestAnimationFrame(tick);
  };
  tick();
}
function stopMeter() {
  cancelAnimationFrame(meterRaf);
  audioCtx?.close().catch(() => { /* ignore */ });
  audioCtx = null;
  setLevel(0);
}
function setLevel(l: number) {
  $("ring-level").style.strokeDasharray = `${(RING_ARC * l).toFixed(1)} 629`;
}

function refreshVad() {
  const s = getVisualVadState();
  const chip = $("vad-chip");
  if (s === "speaking") setChip(chip, "ok", "lips", "Lips moving");
  else if (s === "silent") setChip(chip, "", "lips", "Lips still");
  else if (s === "no_face") setChip(chip, "warn", "warn", "No face");
  else setChip(chip, "", "off", "Camera off");
}

// ---------------------------------------------------------------- lip check (camera, local only)

const LIP_PAD_MS = 300, LIP_MIN_MS = 300;
let lipOn = localStorage.getItem("ankahi.lipcheck") !== "off";
let camAvailable = true;
let camAsked = false;

async function initLipUi() {
  const box = $<HTMLInputElement>("lipcheck");
  camAvailable = await cameraAvailable();
  const sync = () => {
    box.checked = lipOn && camAvailable;
    box.disabled = !camAvailable;
    $("lipcheck-note").textContent = camAvailable ? "" : "No camera found, so lip check is off.";
    setLipCheck(box.checked);
  };
  box.addEventListener("change", () => {
    lipOn = box.checked;
    localStorage.setItem("ankahi.lipcheck", lipOn ? "on" : "off");
    sync();
    if (lipOn && !cameraActive()) camAsked = false;
  });
  sync();
  // Start the camera at load only if permission was already granted earlier.
  try {
    const p = await navigator.permissions.query({ name: "camera" as PermissionName });
    if (p.state === "granted" && lipOn && camAvailable) {
      startVad(await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30 } })).then(() => { /* ok */ });
    }
  } catch { /* permissions API unsupported: ask on first press */ }
}

/** Mic (+ camera once, in the same prompt). Returns the audio-only stream for recording. */
async function getMicAndCamera(): Promise<MediaStream> {
  const audio = { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true };
  if (lipOn && camAvailable && !cameraActive() && !camAsked) {
    camAsked = true;
    try {
      const both = await navigator.mediaDevices.getUserMedia({ audio, video: { width: 640, height: 480, frameRate: 30 } });
      const vt = both.getVideoTracks();
      const mic = new MediaStream(both.getAudioTracks());
      await startVad(new MediaStream(vt));
      return mic;
    } catch {
      camAvailable = false;
      ($("lipcheck") as HTMLInputElement).disabled = true; ($("lipcheck") as HTMLInputElement).checked = false;
      $("lipcheck-note").textContent = "Camera not available, so lip check is off.";
      setLipCheck(false);
    }
  }
  return navigator.mediaDevices.getUserMedia({ audio });
}

function encodeWav(x: Float32Array, sr: number): Blob {
  const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
  const w = (o: number, t: string) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

/** Keep only [startMs - pad, endMs + pad] of the recording (ms from recording start). */
async function trimAudio(blob: Blob, startMs: number, endMs: number): Promise<Blob> {
  try {
    const ctx = new AudioContext({ sampleRate: 16000 });
    const dec = await ctx.decodeAudioData(await blob.arrayBuffer());
    ctx.close().catch(() => { /* ignore */ });
    const sr = dec.sampleRate, ch = dec.getChannelData(0);
    const a = Math.max(0, Math.floor((startMs - LIP_PAD_MS) / 1000 * sr));
    const b = Math.min(ch.length, Math.ceil((endMs + LIP_PAD_MS) / 1000 * sr));
    return b > a ? encodeWav(ch.slice(a, b), sr) : blob;
  } catch { return blob; }
}

// ---------------------------------------------------------------- recording (hold, or tap to toggle)

function pickMime(): string {
  for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
    if (MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

let starting = false;
let releaseRequested = false;
let pressedAt = 0;
let recStart = 0;
let clock = 0;

function setMicUi(on: boolean) {
  const mic = $("mic");
  mic.setAttribute("aria-pressed", String(on));
  $("mic-label").textContent = on ? "Release to send" : "Hold to talk";
  if (!on) { window.clearInterval(clock); }
}

async function startRecording() {
  showError("");
  const stream = await getMicAndCamera();
  const mime = pickMime();
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks: Blob[] = [];
  const gated = lipOn && cameraActive();
  // Short webcam clip for visual phrase-bank matching (only while the camera is on; the backend ignores it
  // unless the user has an enrolled phrase bank). Any failure here just means audio-only matching.
  const vchunks: Blob[] = [];
  let vrec: MediaRecorder | null = null;
  const vs = videoStream();
  if (vs && vs.getVideoTracks().length) {
    try {
      const vm = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((m) => MediaRecorder.isTypeSupported(m));
      vrec = new MediaRecorder(new MediaStream(vs.getVideoTracks()), vm ? { mimeType: vm, videoBitsPerSecond: 600_000 } : undefined);
      vrec.ondataavailable = (e) => { if (e.data.size) vchunks.push(e.data); };
      vrec.start(500);
    } catch { vrec = null; }
  }
  const stopVideo = (): Promise<Blob | null> => new Promise((resolve) => {
    if (!vrec || vrec.state === "inactive") { resolve(null); return; }
    const t = vrec.mimeType || "video/webm";
    vrec.onstop = () => resolve(vchunks.length ? new Blob(vchunks, { type: t }) : null);
    try { vrec.stop(); } catch { resolve(null); }
  });
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    const videoBlob = await stopVideo();
    stopMeter();
    window.clearTimeout(stopTimer);
    setMicUi(false);
    let out = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
    if (gated) {
      const act = endActivity();
      if (act.covered < LIP_MIN_MS) {
        $("rec-status").textContent = "";
        showError("We didn't see your lips move. Try again facing the camera, or turn off lip check.");
        return;
      }
      out = await trimAudio(out, act.start - actStart, act.end - actStart);
    }
    await sendUtterance(out, videoBlob);
  };
  rec.start(250);
  const actStart = gated ? beginActivity() : 0;
  recorder = rec;
  startMeter(stream);
  setMicUi(true);
  recStart = Date.now();
  clock = window.setInterval(() => {
    const s = Math.floor((Date.now() - recStart) / 1000);
    $("rec-status").textContent = `Recording ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} (max ${MAX_SECONDS} s)`;
  }, 500);
  $("rec-status").textContent = "Recording 0:00";
  stopTimer = window.setTimeout(() => stopRecording(), MAX_SECONDS * 1000);
}

function stopRecording() {
  if (recorder && recorder.state !== "inactive") recorder.stop();
  recorder = null;
}

async function press() {
  if (recorder) { stopRecording(); return; } // tap-to-toggle: second tap stops
  if (starting) return;
  starting = true; releaseRequested = false; pressedAt = Date.now();
  try { await startRecording(); } catch (e) { showError(`Microphone unavailable: ${e}`); setMicUi(false); }
  starting = false;
  if (releaseRequested && Date.now() - pressedAt >= HOLD_MS) stopRecording();
}
function release() {
  if (starting) { releaseRequested = true; return; }
  if (recorder && Date.now() - pressedAt >= HOLD_MS) stopRecording(); // short press = tap: keep recording
}

async function sendUtterance(blob: Blob, video: Blob | null = null) {
  $("rec-status").textContent = "Working it out...";
  try {
    const r = await api.utterance(blob, lang(), userId(), getHistory(), vocab(), video);
    lastResult = r;
    renderResult(r);
    $("rec-status").textContent = "";
  } catch (e) {
    $("rec-status").textContent = "";
    showError(`Could not process that. Please try again. (${e})`);
  }
}

// ---------------------------------------------------------------- rendering

const DIDNT_CATCH = "Didn't catch that. Please try again.";

function renderResult(r: UtteranceResponse) {
  const c = r.correction;
  candidates = c.no_speech ? [] : r.candidates?.length ? r.candidates : [c.sentence];
  picked = 0;
  $("heard-empty").textContent = c.no_speech ? DIDNT_CATCH : "Nothing yet. Hold the button and speak.";
  renderCandidates();
  renderSentence();
  $("speech-status").textContent = r.speech ? "" : speechStatusText(r.speech_status);
  setModeUi(r.mode, r.mock);
  renderDev(r);
  if (r.speech) { play(r.speech, r.mock); pushHistory(c.sentence); }
  else $("player").hidden = true;
}

function renderCandidates() {
  $("heard-empty").hidden = candidates.length > 0;
  $("cands").replaceChildren(...candidates.map((text, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "cand"; b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(i === picked));
    const t = document.createElement("span"); t.className = "cand-text"; t.textContent = text;
    b.append(t);
    const tags = document.createElement("span"); tags.className = "cand-tags";
    if (i === 0) { const chip = document.createElement("span"); chip.className = "chip"; chip.textContent = "Suggested"; tags.append(chip); }
    if (i === picked) { const sel = document.createElement("span"); sel.className = "chip ok"; sel.textContent = "✓ Selected"; tags.append(sel); }
    if (tags.childElementCount) b.append(tags);
    b.addEventListener("click", () => { picked = i; renderCandidates(); renderSentence(); });
    return b;
  }));
}

function renderSentence() {
  const r = lastResult;
  const text = candidates[picked] ?? "";
  $("sentence").textContent = r?.correction.no_speech ? DIDNT_CATCH : text;
  $<HTMLInputElement>("edit").value = text;
  $("edit-box").hidden = !r;
  $<HTMLButtonElement>("speak").disabled = !text;
  const chip = $("conf-chip"), gauge = $("gauge");
  if (!r) return;
  const c = r.correction;
  chip.hidden = false; gauge.hidden = false;
  let kind: "ok" | "warn" | "bad";
  if (c.no_speech) { setChip(chip, "bad", "bad", "Didn't catch that"); kind = "bad"; }
  else if (picked !== 0) { setChip(chip, "ok", "ok", "You chose this"); kind = "ok"; }
  else if (c.needs_confirm && c.confidence < 0.25) { setChip(chip, "bad", "bad", "Unclear: please try again"); kind = "bad"; }
  else if (c.needs_confirm) { setChip(chip, "warn", "warn", "Please confirm"); kind = "warn"; }
  else { setChip(chip, "ok", "ok", "Confident"); kind = "ok"; }
  gauge.className = `gauge ${kind}`;
  const pct = Math.round(c.confidence * 100);
  $("g-text").textContent = `${pct}%`;
  $("g-val").style.strokeDasharray = `${(164 * c.confidence).toFixed(1)} 164`;
}

function speechStatusText(s: string): string {
  if (s === "needs_confirm") return "Not spoken yet. Check the sentence, then press Speak.";
  if (s === "no_voice") return tryMode ? "Press Speak to hear it in a public sample voice." : "No registered voice for this user. Register one under Voice and consent.";
  if (s === "tts_unavailable") return "Voice module not ready on the desktop.";
  if (s === "no_consent") return "Voice consent missing or revoked.";
  return s;
}

function updateSpeakButton() {
  $("speak").textContent = tryMode ? "Speak (public sample voice)" : api.mode === "fallback" || !getVoiceId() ? "Speak (stock voice)" : "Speak in my voice";
  if (api.mode !== "fallback" && getVoiceId() && thirdParty() && voiceLabel) $("speak").textContent = `Speak in my voice (Speaking as: ${voiceLabel})`;
}

const TIER_LABEL: Record<string, string> = {
  asr: "ASR", "phrasebank+correct": "Phrase bank + corrector", correct: "Corrector", none: "Didn't catch that",
};

function renderDev(r: UtteranceResponse) {
  const c = r.correction;
  $("dev-tier").textContent = `Answered by: ${TIER_LABEL[r.tier ?? "correct"] ?? r.tier}`;
  $("dev-match").replaceChildren(...(r.match ?? []).map((h) => {
    const li = document.createElement("li");
    li.textContent = `${h.text}  (fused ${h.score.toFixed(2)}${h.audio != null ? `, audio ${h.audio.toFixed(2)}` : ""}${h.visual != null ? `, visual ${h.visual.toFixed(2)}` : ""}${h.w_v != null ? `, visual weight ${h.w_v.toFixed(2)}` : ""})`;
    return li;
  }));
  $("dev-match-h").hidden = !(r.match && r.match.length);
  $("dev-meta").textContent = `mode ${r.mode} | corrector ${c.backend === "skip" ? "skip: Answered without LLM (guesses agreed)" : c.backend}/${c.mode} | confidence ${c.confidence.toFixed(2)} | asr ${r.asr.model_id}${r.mock ? " | MOCK" : ""}`;
  renderTimings(r.timings);
  $("dev-nbest").replaceChildren(...r.asr.hypotheses.map((h) => {
    const li = document.createElement("li");
    li.textContent = `${h.text}  (score ${h.score.toFixed(3)})`;
    return li;
  }));
}

function renderTimings(ts: Timing[]) {
  const max = Math.max(1, ...ts.map((t) => t.ms));
  $("dev-timings").replaceChildren(...ts.map((t) => {
    const row = document.createElement("div"); row.className = "bar";
    const n = document.createElement("span"); n.textContent = t.stage;
    const track = document.createElement("div");
    const bar = document.createElement("i"); bar.style.width = `${(100 * t.ms / max).toFixed(1)}%`;
    track.append(bar);
    const v = document.createElement("span"); v.className = "mono"; v.textContent = `${t.ms.toFixed(0)} ms`;
    row.append(n, track, v);
    return row;
  }));
}

function play(s: SpeakResult, mock: boolean) {
  $("player").hidden = false;
  const label = s.engine === "sarvam_stock"
    ? (api.mode === "fallback" ? "stock voice, not a clone" : "stock voice, not a clone: no voice registered yet (Voice and consent tab); only the text goes to Sarvam")
    : thirdParty() ? `cloned voice of ${voiceLabel || "someone else"}, with their consent` : "your cloned voice";
  $("engine").textContent = `${label}${mock || s.mock ? " (placeholder tone)" : ""}`;
  const audio = $<HTMLAudioElement>("audio");
  audio.src = `data:audio/wav;base64,${s.wav_b64}`;
  audio.play().catch(() => { /* autoplay blocked: user presses play */ });
}

async function speakText(text: string) {
  showError("");
  if (!text.trim()) return;
  $("speech-status").textContent = "Speaking...";
  try {
    const s = await api.speak(text, lang(), api.mode === "fallback" || tryMode ? null : getVoiceId(), userId());
    $("speech-status").textContent = "";
    play(s, !!s.mock);
    if (s.timings) renderTimings(s.timings);
    pushHistory(text);
  } catch (e) {
    $("speech-status").textContent = "";
    showError(`Could not speak that. Please try again. (${e})`);
  }
}

// ---------------------------------------------------------------- consent + voice registration

function audioDuration(file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    const a = new Audio();
    a.preload = "metadata";
    a.onloadedmetadata = () => { URL.revokeObjectURL(a.src); resolve(a.duration); };
    a.onerror = () => reject(new Error("could not read the audio file"));
    a.src = URL.createObjectURL(file);
  });
}

/** Status shown both at the top of the voice card and right under the Register button (where the user is looking). */
function regStatus(msg: string) {
  $("voice-status").textContent = msg;
  $("register-status").textContent = msg;
}

async function registerVoice(ev: SubmitEvent) {
  ev.preventDefault();
  const status = { set textContent(m: string) { regStatus(m); } };
  const stmts = Array.from(document.querySelectorAll<HTMLInputElement>(".stmt"));
  if (!stmts.every((c) => c.checked)) { status.textContent = "All three consent statements must be ticked."; return; }
  const upload = $<HTMLInputElement>("ref-file").files?.[0];
  let file: File;
  let refText: string;
  if (upload) {
    file = upload;
    refText = $<HTMLTextAreaElement>("ref-text").value.trim();
    if (!refText) { status.textContent = "Type the exact transcript of the uploaded recording."; return; }
    try {
      const d = await audioDuration(file);
      if (Number.isFinite(d) && (d < 10 || d > 30)) { status.textContent = `Recording is ${d.toFixed(1)} s; it must be 10-30 s.`; return; }
    } catch { /* let the backend decide */ }
  } else {
    if (!refRec.ready) {
      status.textContent = refRec.started
        ? `Only ${refRec.selection.total.toFixed(1)} s of speech so far; record ${refRec.complete ? "the sentences again a little more slowly" : "the remaining sentences"} (at least ${MIN_TOTAL_S} s).`
        : "Record the sentences above first (or upload a recording instead).";
      return;
    }
    file = new File([refRec.wav()], "reference.wav", { type: "audio/wav" });
    refText = refRec.transcript();
  }
  const consent: ConsentRecord = {
    user_id: userId(),
    voice_owner_name: $<HTMLInputElement>("owner").value.trim(),
    speaker_is_user: (document.querySelector<HTMLInputElement>('input[name="speaker"]:checked')?.value ?? "self") === "self",
    purpose: PURPOSE,
    granted_at: new Date().toISOString(),
    revoked_at: null,
    consent_given_by: "self",
  };
  if (!consent.speaker_is_user) {
    const rel = $<HTMLInputElement>("relationship").value.trim();
    if (!consent.voice_owner_name || !rel) { status.textContent = "For someone else's voice, enter the owner's name and your relationship."; return; }
    consent.consent_given_by = $<HTMLSelectElement>("consent-by").value as ConsentRecord["consent_given_by"];
    consent.relationship = rel;
  }
  status.textContent = "Registering voice (first time can take a minute)...";
  try {
    const { voice_id } = await api.registerVoice(file, refText, consent);
    localStorage.setItem(voiceKey(), voice_id);
    localStorage.setItem(consentKey(), JSON.stringify(consent));
    localStorage.removeItem(voiceLabelKey());
    status.textContent = "Voice registered. Making a short sample so you can check it...";
    $("consent-form").hidden = true;
    void playVoiceSample(voice_id);
  } catch (e) {
    status.textContent = String(e);
  }
  void loadVoiceLabel();
}

async function playVoiceSample(voiceId: string) {
  const status = { set textContent(m: string) { regStatus(m); } };
  const l = lang();
  try {
    const s = await api.speak(SAMPLE_SENTENCE[l] ?? SAMPLE_SENTENCE.en, l, voiceId, userId());
    const a = $<HTMLAudioElement>("voice-sample");
    a.src = `data:audio/wav;base64,${s.wav_b64}`;
    $("voice-sample-box").hidden = false;
    status.textContent = "Voice registered. Listen to the sample; if it does not sound like you, record the reference again.";
    a.play().catch(() => { /* autoplay blocked: press play */ });
  } catch (e) {
    status.textContent = `Voice registered, but the sample could not be made: ${e}`;
  }
}

function updateRefTotal() {
  const sel = refRec.selection, n = refRec.prompts.length;
  const used = sel.idx.length < refRec.prompts.filter((_, i) => i < n).length && refRec.complete
    ? ` The first ${sel.idx.length} sentences (${sel.total.toFixed(1)} s) will be used; that is plenty.` : "";
  $("ref-total").textContent = !refRec.started ? ""
    : refRec.ready ? `${sel.total.toFixed(1)} s of speech. Ready to register.${used}`
    : `${sel.total.toFixed(1)} s of speech so far (needs at least ${MIN_TOTAL_S} s).`;
}
const refRec = new RefRecorder($("ref-rec"), updateRefTotal);

async function revokeVoice() {
  const vid = getVoiceId();
  if (!vid || !confirm("Revoke consent and delete the reference recording and voice data?")) return;
  try {
    await api.revokeVoice(vid);
    localStorage.removeItem(voiceKey());
    localStorage.removeItem(consentKey());
    $("voice-status").textContent = "Consent revoked; voice data deleted.";
  } catch (e) {
    $("voice-status").textContent = String(e);
  }
  refreshVoiceUi();
}

// ---------------------------------------------------------------- settings, tabs, wiring

function showTab(which: "talk" | "voice") {
  for (const t of ["talk", "voice"]) {
    $(`tab-${t}`).hidden = t !== which;
    $(`t-${t}`).setAttribute("aria-selected", String(t === which));
  }
}
$("t-talk").addEventListener("click", () => showTab("talk"));
$("t-voice").addEventListener("click", () => showTab("voice"));

for (const b of Array.from(document.querySelectorAll<HTMLButtonElement>("#lang-seg button"))) {
  b.addEventListener("click", () => {
    currentLang = b.dataset.lang as Lang;
    if (!$("consent-form").hidden) refRec.setLang(currentLang);
    document.querySelectorAll("#lang-seg button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
  });
}

// Mic: pointer + Space (hold) and tap-to-toggle.
const mic = $("mic");
mic.addEventListener("pointerdown", (e) => { e.preventDefault(); mic.setPointerCapture(e.pointerId); void press(); });
mic.addEventListener("pointerup", release);
mic.addEventListener("pointercancel", release);
mic.addEventListener("keydown", (e) => {
  if (e.key === " " && !e.repeat) { e.preventDefault(); void press(); }
  else if (e.key === "Enter" && !e.repeat) { e.preventDefault(); if (recorder) stopRecording(); else void press(); }
});
mic.addEventListener("keyup", (e) => { if (e.key === " ") { e.preventDefault(); release(); } });
document.addEventListener("keydown", (e) => {
  const t = e.target as HTMLElement;
  if (e.key === " " && !e.repeat && !$("tab-talk").hidden && t === document.body) { e.preventDefault(); void press(); }
});
document.addEventListener("keyup", (e) => { if (e.key === " " && (e.target as HTMLElement) === document.body) release(); });

$("speak").addEventListener("click", () => {
  const edited = $<HTMLInputElement>("edit").value.trim();
  speakText(edited || candidates[picked] || "");
});
$<HTMLInputElement>("edit").addEventListener("input", () => {
  const v = $<HTMLInputElement>("edit").value;
  $("sentence").textContent = v;
  $<HTMLButtonElement>("speak").disabled = !v.trim();
});
$("recheck").addEventListener("click", () => { showError(""); selectBackend(); });
$("open-settings").addEventListener("click", () => $<HTMLDialogElement>("settings").showModal());
$("user-id").addEventListener("change", refreshVoiceUi);
$("rerecord").addEventListener("click", () => {
  $("consent-form").hidden = false;
  $("voice-sample-box").hidden = true;
  refRec.setLang(lang());
  $("owner").focus();
});


const themeSel = $<HTMLSelectElement>("theme");
function applyTheme() {
  let t = themeSel.value;
  if (t === "auto") t = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  document.documentElement.dataset.theme = t;
}
themeSel.value = localStorage.getItem("ankahi.theme") || "auto";
themeSel.addEventListener("change", () => { localStorage.setItem("ankahi.theme", themeSel.value); applyTheme(); });
matchMedia("(prefers-color-scheme: light)").addEventListener("change", applyTheme);

const motion = $<HTMLInputElement>("motion");
motion.checked = localStorage.getItem("ankahi.motion") === "reduce";
motion.addEventListener("change", () => {
  localStorage.setItem("ankahi.motion", motion.checked ? "reduce" : "auto");
  if (motion.checked) document.documentElement.dataset.motion = "reduce"; else delete document.documentElement.dataset.motion;
});

const devToggle = $<HTMLInputElement>("devtoggle");
devToggle.checked = localStorage.getItem("ankahi.dev") === "1";
const applyDev = () => { $("dev").hidden = !devToggle.checked; };
devToggle.addEventListener("change", () => { localStorage.setItem("ankahi.dev", devToggle.checked ? "1" : "0"); applyDev(); });
applyDev();

$<HTMLFormElement>("consent-form").addEventListener("submit", registerVoice);
for (const r of document.querySelectorAll<HTMLInputElement>('input[name="speaker"]')) {
  r.addEventListener("change", () => {
    const other = document.querySelector<HTMLInputElement>('input[name="speaker"]:checked')?.value === "other";
    $("other-fields").hidden = !other;
    $<HTMLInputElement>("relationship").required = other;
  });
}
$("revoke").addEventListener("click", revokeVoice);
$<HTMLInputElement>("ref-file").addEventListener("change", async () => {
  const f = $<HTMLInputElement>("ref-file").files?.[0];
  $("ref-info").textContent = "";
  if (f) try { $("ref-info").textContent = `Length: ${(await audioDuration(f)).toFixed(1)} s`; } catch { /* ignore */ }
});

if ("serviceWorker" in navigator && import.meta.env.PROD) {
  navigator.serviceWorker.register("/sw.js").catch(() => { /* PWA is optional */ });
}

void initLipUi();
refreshVad();
window.setInterval(refreshVad, 500);
refreshVoiceUi();
selectBackend();
