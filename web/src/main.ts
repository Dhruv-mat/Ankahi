// Ankahi single page: record -> n-best -> corrected sentence -> (confirm) -> synthetic voice.
// Deliberately unstyled until the design phase.

import { Api, FALLBACK_BASE, PRIMARY_BASE, TOKEN_KEY, type ConsentRecord, type Lang, type SpeakResult, type Timing, type UtteranceResponse } from "./api";
import { getVisualVadState } from "./vad";

const MAX_SECONDS = 30;
const PURPOSE = "speak on my behalf in Ankahi";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

let api = new Api(PRIMARY_BASE, "local");
let recorder: MediaRecorder | null = null;
let stopTimer: number | undefined;
let lastResult: UtteranceResponse | null = null;

const lang = () => $<HTMLSelectElement>("lang").value as Lang;
const userId = () => $<HTMLInputElement>("user-id").value.trim();
const vocab = () => $<HTMLInputElement>("vocab").value.split(",").map((s) => s.trim()).filter(Boolean);

function showError(msg: string) { $("error").textContent = msg; }

// ---------------------------------------------------------------- per-user local state

const historyKey = () => `ankahi.history.${userId()}`;
const voiceKey = () => `ankahi.voice.${userId()}`;

function getHistory(): string[] {
  try { return JSON.parse(localStorage.getItem(historyKey()) || "[]"); } catch { return []; }
}
function pushHistory(s: string) {
  localStorage.setItem(historyKey(), JSON.stringify([...getHistory(), s].slice(-10)));
}
function getVoiceId(): string | null { return localStorage.getItem(voiceKey()); }

function refreshVoiceUi() {
  const vid = getVoiceId();
  $("voice-current").textContent = vid ? `Registered voice for "${userId()}": ${vid}` : `No voice registered for "${userId()}".`;
  $<HTMLButtonElement>("revoke").disabled = !vid;
}

// ---------------------------------------------------------------- backend selection

async function selectBackend() {
  $("mode").textContent = "checking...";
  $("offline").hidden = true;
  try {
    const local = new Api(PRIMARY_BASE, "local");
    const h = await local.health();
    api = new Api(PRIMARY_BASE, h.mode);
    setModeUi(h.mode, h.mock, false);
  } catch {
    // Desktop unreachable: use the fallback backend in fallback mode.
    api = new Api(FALLBACK_BASE, "fallback");
    try {
      const h = await api.health();
      setModeUi("fallback", h.mock, true);
    } catch {
      setModeUi("fallback", false, true);
      // Never render backend URLs: on screen (demo video) they would expose the tunnel address.
      console.warn("no backend reachable", PRIMARY_BASE, FALLBACK_BASE);
      showError("No backend reachable (desktop offline and fallback unavailable).");
    }
  }
}

function setModeUi(mode: string, mock: boolean, offline: boolean) {
  $("mode").textContent = mode;
  $("offline").hidden = !offline;
  $("mock").hidden = !mock;
}

// ---------------------------------------------------------------- recording

function pickMime(): string {
  for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
    if (MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

async function startRecording() {
  showError("");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true },
  });
  const mime = pickMime();
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks: Blob[] = [];
  let lipActiveChunks = 0;
  rec.ondataavailable = (e) => {
    if (e.data.size) chunks.push(e.data);
    // Visual VAD hook (stub returns "speaking"); the vision-engineer replaces web/src/vad.ts.
    if (getVisualVadState() === "speaking") lipActiveChunks++;
  };
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    window.clearTimeout(stopTimer);
    $("record").textContent = "Record";
    if (lipActiveChunks === 0) { $("rec-status").textContent = "No lip movement seen; nothing sent."; return; }
    await sendUtterance(new Blob(chunks, { type: rec.mimeType || "audio/webm" }));
  };
  rec.start(250);
  recorder = rec;
  $("record").textContent = "Stop";
  $("rec-status").textContent = `Recording (max ${MAX_SECONDS} s)...`;
  stopTimer = window.setTimeout(() => stopRecording(), MAX_SECONDS * 1000);
}

function stopRecording() {
  if (recorder && recorder.state !== "inactive") recorder.stop();
  recorder = null;
}

async function sendUtterance(blob: Blob) {
  $("rec-status").textContent = "Processing...";
  try {
    const r = await api.utterance(blob, lang(), userId(), getHistory(), vocab());
    lastResult = r;
    renderResult(r);
    $("rec-status").textContent = "";
  } catch (e) {
    $("rec-status").textContent = "";
    showError(String(e));
  }
}

// ---------------------------------------------------------------- rendering

function renderResult(r: UtteranceResponse) {
  $("result").hidden = false;
  const ol = $("nbest");
  ol.replaceChildren(...r.asr.hypotheses.map((h) => {
    const li = document.createElement("li");
    li.textContent = `${h.text}  (score ${h.score.toFixed(3)})`;
    return li;
  }));
  const c = r.correction;
  $("sentence").textContent = c.sentence;
  $("conf").textContent = `Confidence ${(c.confidence * 100).toFixed(0)}% | ${c.mode} | backend ${c.backend} | ASR ${r.asr.model_id}` + (r.mock ? " | MOCK" : "");
  $("confirm").hidden = !c.needs_confirm;
  $<HTMLInputElement>("edit").value = c.sentence;
  $("speech-status").textContent = r.speech ? "" : speechStatusText(r.speech_status);
  setModeUi(r.mode, r.mock, !$("offline").hidden);
  renderTimings(r.timings);
  if (r.speech) { play(r.speech, r.mock); pushHistory(c.sentence); }
  else $("player").hidden = true;
}

function speechStatusText(s: string): string {
  if (s === "needs_confirm") return "Not spoken yet: confirm or edit first.";
  if (s === "no_voice") return "No registered voice for this user: register one below to hear it spoken.";
  if (s === "tts_unavailable") return "Voice module not ready on the desktop.";
  if (s === "no_consent") return "Voice consent missing or revoked.";
  return s;
}

function renderTimings(ts: Timing[]) {
  $("timings-box").hidden = false;
  $("timings").replaceChildren(...ts.map((t) => {
    const tr = document.createElement("tr");
    for (const v of [t.stage, t.ms.toFixed(0)]) { const td = document.createElement("td"); td.textContent = v; tr.append(td); }
    return tr;
  }));
}

function play(s: SpeakResult, mock: boolean) {
  $("player").hidden = false;
  const label = s.engine === "sarvam_stock" ? "stock voice (not a clone)" : `cloned voice ${s.voice_id ?? ""}`;
  $("engine").textContent = `(${s.engine}, ${label}${mock || s.mock ? ", MOCK tone" : ""})`;
  const audio = $<HTMLAudioElement>("audio");
  audio.src = `data:audio/wav;base64,${s.wav_b64}`;
  audio.play().catch(() => { /* autoplay blocked: user presses play */ });
}

async function speakText(text: string) {
  showError("");
  if (!text.trim()) return;
  try {
    const s = await api.speak(text, lang(), api.mode === "fallback" ? null : getVoiceId(), userId());
    $("confirm").hidden = true;
    $("speech-status").textContent = "";
    play(s, !!s.mock);
    if (s.timings) renderTimings(s.timings);
    pushHistory(text);
  } catch (e) {
    showError(String(e));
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

async function registerVoice(ev: SubmitEvent) {
  ev.preventDefault();
  const status = $("voice-status");
  const stmts = Array.from(document.querySelectorAll<HTMLInputElement>(".stmt"));
  if (!stmts.every((c) => c.checked)) { status.textContent = "All three consent statements must be ticked."; return; }
  const file = $<HTMLInputElement>("ref-file").files?.[0];
  if (!file) { status.textContent = "Choose a reference recording."; return; }
  try {
    const d = await audioDuration(file);
    if (Number.isFinite(d) && (d < 10 || d > 30)) { status.textContent = `Recording is ${d.toFixed(1)} s; it must be 10-30 s.`; return; }
  } catch { /* let the backend decide */ }
  const consent: ConsentRecord = {
    user_id: userId(),
    voice_owner_name: $<HTMLInputElement>("owner").value.trim(),
    speaker_is_user: (document.querySelector<HTMLInputElement>('input[name="speaker"]:checked')?.value ?? "self") === "self",
    purpose: PURPOSE,
    granted_at: new Date().toISOString(),
    revoked_at: null,
  };
  status.textContent = "Registering voice (first time can take a minute)...";
  try {
    const { voice_id } = await api.registerVoice(file, $<HTMLTextAreaElement>("ref-text").value.trim(), consent);
    localStorage.setItem(voiceKey(), voice_id);
    status.textContent = `Voice registered: ${voice_id}`;
  } catch (e) {
    status.textContent = String(e);
  }
  refreshVoiceUi();
}

async function revokeVoice() {
  const vid = getVoiceId();
  if (!vid || !confirm("Revoke consent and delete the reference recording and voice data?")) return;
  try {
    await api.revokeVoice(vid);
    localStorage.removeItem(voiceKey());
    $("voice-status").textContent = "Consent revoked; voice data deleted.";
  } catch (e) {
    $("voice-status").textContent = String(e);
  }
  refreshVoiceUi();
}

// ---------------------------------------------------------------- wiring

$("record").addEventListener("click", () => {
  if (recorder) stopRecording();
  else startRecording().catch((e) => showError(`Microphone: ${e}`));
});
$("confirm-btn").addEventListener("click", () => lastResult && speakText(lastResult.correction.sentence));
$("edit-btn").addEventListener("click", () => speakText($<HTMLInputElement>("edit").value));
$("recheck").addEventListener("click", () => { showError(""); selectBackend(); });
$("user-id").addEventListener("change", refreshVoiceUi);
const tokenInput = $<HTMLInputElement>("api-token");
tokenInput.value = localStorage.getItem(TOKEN_KEY) ?? "";
tokenInput.addEventListener("change", () => {
  const t = tokenInput.value.trim();
  if (t) localStorage.setItem(TOKEN_KEY, t); else localStorage.removeItem(TOKEN_KEY);
});
$<HTMLFormElement>("consent-form").addEventListener("submit", registerVoice);
$("revoke").addEventListener("click", revokeVoice);
$<HTMLInputElement>("ref-file").addEventListener("change", async () => {
  const f = $<HTMLInputElement>("ref-file").files?.[0];
  $("ref-info").textContent = "";
  if (f) try { $("ref-info").textContent = `Length: ${(await audioDuration(f)).toFixed(1)} s`; } catch { /* ignore */ }
});

if ("serviceWorker" in navigator && import.meta.env.PROD) {
  navigator.serviceWorker.register("/sw.js").catch(() => { /* PWA is optional */ });
}

refreshVoiceUi();
selectBackend();
