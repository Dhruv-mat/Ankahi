// Recording mode: lossless PCM capture (AudioWorklet) -> 16-bit WAV -> upload to /api/v1/record/*.
// Deliberately unstyled. MediaRecorder is used only for the video track of Video mode.

import { PRIMARY_BASE, TOKEN_KEY } from "./api";

type Lang = "hi" | "en" | "ta";
interface PromptRow { id: string; text: string }
interface Stats { path?: string; duration_s: number; peak_dbfs: number; rms_dbfs: number; clipped_fraction: number; sample_rate_in: number }
interface Take { wav: Blob; video?: Blob; durationS: number; peakDb: number; rmsDb: number; sampleRate: number }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const BASE = PRIMARY_BASE;
const DEV_KEY = "ankahi.recdev";
const VOCAB_KEY = "ankahi.vocab";
const db = (x: number) => (x > 1e-6 ? 20 * Math.log10(x) : -120);
const fmtDb = (x: number) => (x <= -119 ? "-inf" : x.toFixed(1));

// ------------------------------------------------------------------ token + api
const tokenEl = $<HTMLInputElement>("token");
tokenEl.value = localStorage.getItem(TOKEN_KEY) ?? "";
tokenEl.addEventListener("change", () => { localStorage.setItem(TOKEN_KEY, tokenEl.value.trim()); void refreshAll(); });
const auth = (): Record<string, string> => {
  const t = (localStorage.getItem(TOKEN_KEY) ?? "").trim();
  return t ? { Authorization: `Bearer ${t}` } : {};
};
async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + "/api/v1" + path, { ...init, headers: { ...auth(), ...(init?.headers ?? {}) } });
  if (!res.ok) {
    let msg = `${res.status}`;
    try { const j = await res.json(); msg += ": " + (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)); } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

// ------------------------------------------------------------------ audio capture
const WORKLET = `
class Cap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.buf[this.n++] = ch[i];
        if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
      }
    }
    return true;
  }
}
registerProcessor("cap", Cap);
`;

class Mic {
  stream: MediaStream | null = null;
  ctx: AudioContext | null = null;
  withVideo = false;
  deviceId = "";
  collecting = false;
  chunks: Float32Array[] = [];
  takePeak = 0;
  recent: number[] = [];
  rec: MediaRecorder | null = null;
  vchunks: Blob[] = [];
  vmime = "";
  onLevel: (rms: number, peak: number) => void = () => {};

  async ensure(withVideo: boolean): Promise<void> {
    const dev = localStorage.getItem(DEV_KEY) ?? "";
    if (this.stream && this.ctx && this.withVideo === withVideo && this.deviceId === dev) return;
    this.close();
    const audio: MediaTrackConstraints = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 };
    const tries: MediaTrackConstraints[] = dev ? [{ ...audio, deviceId: { exact: dev } }, audio] : [audio];
    let err: unknown;
    for (const a of tries) {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ audio: a, video: withVideo });
        break;
      } catch (e) { err = e; }
    }
    if (!this.stream) throw err;
    this.withVideo = withVideo;
    this.deviceId = dev;
    const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.ctx = new AC(); // native rate; the server resamples
    await this.ctx.resume();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const src = this.ctx.createMediaStreamSource(new MediaStream(this.stream.getAudioTracks()));
    const node = new AudioWorkletNode(this.ctx, "cap", { numberOfInputs: 1, numberOfOutputs: 0 });
    node.port.onmessage = (ev: MessageEvent<Float32Array>) => this.onChunk(ev.data);
    src.connect(node);
    await refreshDevices();
  }

  private onChunk(d: Float32Array): void {
    let peak = 0, sum = 0;
    for (let i = 0; i < d.length; i++) { const a = Math.abs(d[i]); if (a > peak) peak = a; sum += d[i] * d[i]; }
    const rms = Math.sqrt(sum / d.length);
    if (this.collecting) {
      this.chunks.push(d);
      this.takePeak = Math.max(this.takePeak, peak);
      this.recent.push(db(rms));
      if (this.recent.length > 35) this.recent.shift(); // about 1.5 s at 48 kHz
    }
    this.onLevel(rms, peak);
  }

  settings(): MediaTrackSettings | null { return this.stream?.getAudioTracks()[0]?.getSettings() ?? null; }

  start(): void {
    this.chunks = []; this.takePeak = 0; this.recent = []; this.vchunks = [];
    this.collecting = true;
    if (this.withVideo && this.stream) {
      const cands = ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"];
      this.vmime = cands.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
      this.rec = new MediaRecorder(this.stream, this.vmime ? { mimeType: this.vmime } : undefined);
      this.rec.ondataavailable = (e) => { if (e.data.size) this.vchunks.push(e.data); };
      this.rec.start(1000);
    }
  }

  async stop(): Promise<Take> {
    this.collecting = false;
    let video: Blob | undefined;
    if (this.rec) {
      const r = this.rec;
      await new Promise<void>((res) => { r.onstop = () => res(); r.stop(); });
      video = new Blob(this.vchunks, { type: r.mimeType || this.vmime || "video/webm" });
      this.rec = null;
    }
    const n = this.chunks.reduce((a, c) => a + c.length, 0);
    const all = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) { all.set(c, o); o += c.length; }
    this.chunks = [];
    let sum = 0;
    for (let i = 0; i < n; i++) sum += all[i] * all[i];
    const sr = this.ctx?.sampleRate ?? 48000;
    return { wav: encodeWav(all, sr), video, durationS: n / sr, peakDb: db(this.takePeak), rmsDb: db(Math.sqrt(sum / Math.max(n, 1))), sampleRate: sr };
  }

  close(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.stream = null; this.ctx = null;
  }
}

function encodeWav(f: Float32Array, sr: number): Blob {
  const buf = new ArrayBuffer(44 + f.length * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + f.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, f.length * 2, true);
  for (let i = 0; i < f.length; i++) {
    const s = Math.max(-1, Math.min(1, f[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

const mic = new Mic();
let holdPeak = -120;
mic.onLevel = (rms, peak) => {
  const r = db(rms), p = db(peak);
  $<HTMLMeterElement>("meter").value = Math.max(-60, r);
  $("rms").textContent = fmtDb(r);
  holdPeak = Math.max(p, holdPeak - 0.3);
  $("peak").textContent = fmtDb(holdPeak);
  if (mic.collecting) {
    if (p >= -1) $("clip-warn").textContent = " CLIPPING: peak >= -1 dBFS, lower the mic gain or move back.";
    const quiet = mic.recent.length > 10 && Math.max(...mic.recent) < -45;
    $("level-hint").textContent = quiet ? " too quiet (< -45 dBFS): move the mic closer or raise its gain" : "";
  }
};

function showSettings(): void {
  const s = mic.settings();
  if (!s) return;
  const show = (v: unknown) => (v === undefined ? "n/a" : String(v));
  $("settings").textContent =
    `echoCancellation: ${show(s.echoCancellation)}\nnoiseSuppression: ${show(s.noiseSuppression)}\n` +
    `autoGainControl: ${show(s.autoGainControl)}\nsampleRate: ${show(s.sampleRate)} (audio context ${mic.ctx?.sampleRate} Hz)\n` +
    `channelCount: ${show(s.channelCount)}\nlabel: ${mic.stream?.getAudioTracks()[0]?.label}`;
  const on = (["echoCancellation", "noiseSuppression", "autoGainControl"] as const).filter((k) => s[k] === true || s[k] === undefined);
  const w = $("proc-warn");
  w.hidden = on.length === 0;
  w.textContent = on.length
    ? `WARNING: browser audio processing may still be on (${on.join(", ")}). It damages whispers. Use Chrome (Safari ignores these constraints).`
    : "";
}

async function refreshDevices(): Promise<void> {
  const sel = $<HTMLSelectElement>("device");
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  const cur = mic.settings()?.deviceId ?? localStorage.getItem(DEV_KEY) ?? "";
  sel.replaceChildren(...devs.map((d, i) => {
    const o = document.createElement("option");
    o.value = d.deviceId; o.textContent = d.label || `microphone ${i + 1}`;
    o.selected = d.deviceId === cur;
    return o;
  }));
}
$<HTMLSelectElement>("device").addEventListener("change", async (e) => {
  localStorage.setItem(DEV_KEY, (e.target as HTMLSelectElement).value);
  if (mic.stream && !mic.collecting) { try { await mic.ensure(mic.withVideo); showSettings(); } catch (err) { alert(String(err)); } }
});

async function enableMic(video: boolean): Promise<boolean> {
  try {
    await mic.ensure(video);
    showSettings();
    if (video) { const pv = $<HTMLVideoElement>("m-preview"); pv.srcObject = mic.stream; void pv.play(); }
    return true;
  } catch (e) {
    $("settings").textContent = `Could not open the microphone/camera: ${e}`;
    return false;
  }
}
$("mic-enable").addEventListener("click", () => void enableMic(mode === "video"));

// ------------------------------------------------------------------ shared take UI
let onSaved: (() => void) | null = null;

class TakeView {
  take: Take | null = null;
  constructor(private box: HTMLElement, private upload: (t: Take) => Promise<Stats>) {}
  clear(): void { this.take = null; this.box.replaceChildren(); }
  async show(t: Take): Promise<Stats | null> {
    this.take = t;
    return this.send();
  }
  private async send(): Promise<Stats | null> {
    const t = this.take!;
    const box = this.box;
    box.replaceChildren();
    const info = document.createElement("p");
    const base = `Take: ${t.durationS.toFixed(1)} s, peak ${fmtDb(t.peakDb)} dBFS, RMS ${fmtDb(t.rmsDb)} dBFS (browser, ${t.sampleRate} Hz). `;
    info.textContent = base + "Uploading...";
    box.append(info);
    const media = t.video ? document.createElement("video") : document.createElement("audio");
    media.controls = true;
    media.src = URL.createObjectURL(t.video ?? t.wav);
    if (media instanceof HTMLVideoElement) media.width = 320;
    box.append(media);
    const status = document.createElement("p");
    box.append(status);
    try {
      const s = await this.upload(t);
      status.textContent = `Saved ${s.path ?? ""}: ${s.duration_s} s, peak ${s.peak_dbfs} dBFS, RMS ${s.rms_dbfs} dBFS, clipped ${(s.clipped_fraction * 100).toFixed(3)}%, input ${s.sample_rate_in} Hz.`;
      info.textContent = base + "Uploaded.";
      if (s.clipped_fraction > 0) status.textContent += " Some samples clipped: consider re-recording.";
      return s;
    } catch (e) {
      info.textContent = base + "NOT saved.";
      status.style.color = "red";
      status.textContent = `Upload failed: ${e instanceof Error ? e.message : e} `;
      const b = document.createElement("button");
      b.type = "button"; b.textContent = "Retry upload";
      b.onclick = () => void this.send().then((s) => { if (s) onSaved?.(); });
      status.append(b);
      return null;
    }
  }
}

// ------------------------------------------------------------------ tabs
type Mode = "prompts" | "voice" | "video";
let mode: Mode = "prompts";
const busy = () => mic.collecting;
document.querySelectorAll<HTMLButtonElement>(".tab").forEach((b) =>
  b.addEventListener("click", () => setMode(b.dataset.mode as Mode)));
function setMode(m: Mode): void {
  if (busy()) return;
  mode = m;
  document.querySelectorAll<HTMLElement>(".sec").forEach((s) => (s.hidden = s.id !== `sec-${m}`));
  document.querySelectorAll<HTMLButtonElement>(".tab").forEach((b) => (b.disabled = b.dataset.mode === m));
  $("cam-note").textContent = m === "video" ? " (video mode needs camera permission)" : "";
  if (m === "video") void loadVideoPrompts();
}

// ------------------------------------------------------------------ prompts mode
const instr: Record<string, string> = {};
const promptCache: Partial<Record<Lang, PromptRow[]>> = {};
async function getPrompts(lang: Lang): Promise<PromptRow[]> {
  if (!promptCache[lang]) {
    const j = await apiJson<{ prompts: PromptRow[]; instructions: Record<string, string> }>(`/record/prompts?lang=${lang}`);
    promptCache[lang] = j.prompts;
    Object.assign(instr, j.instructions);
  }
  return promptCache[lang]!;
}

type Vocab = Record<Lang, { PERSON: string; MEDICINE: string }>;
const vocab: Vocab = JSON.parse(localStorage.getItem(VOCAB_KEY) ?? "null") ?? {
  hi: { PERSON: "", MEDICINE: "" }, en: { PERSON: "", MEDICINE: "" }, ta: { PERSON: "", MEDICINE: "" },
};
function buildVocabUi(): void {
  const box = $("vocab");
  for (const lang of ["hi", "en", "ta"] as Lang[]) {
    const p = document.createElement("p");
    p.append(`${lang}: `);
    for (const key of ["PERSON", "MEDICINE"] as const) {
      const i = document.createElement("input");
      i.value = vocab[lang][key];
      i.placeholder = `${key} in ${lang} script`;
      i.addEventListener("input", () => {
        vocab[lang][key] = i.value.trim();
        localStorage.setItem(VOCAB_KEY, JSON.stringify(vocab));
        renderPrompt();
      });
      p.append(i, " ");
    }
    box.append(p);
  }
}
const resolve = (lang: Lang, text: string) =>
  text.replace("{PERSON}", vocab[lang].PERSON || "{PERSON}").replace("{MEDICINE}", vocab[lang].MEDICINE || "{MEDICINE}");

const pLang = $<HTMLSelectElement>("p-lang"), pCond = $<HTMLSelectElement>("p-cond");
let pList: PromptRow[] = [];
let pIdx = 0;
let saved = new Map<string, number | null>();
const pid = (r: PromptRow) => String(parseInt(r.id, 10));
const pView = new TakeView($("p-take"), async (t) => {
  const row = pList[pIdx];
  const fd = new FormData();
  fd.append("audio", t.wav, "take.wav");
  fd.append("lang", pLang.value); fd.append("condition", pCond.value);
  fd.append("prompt_id", pid(row));
  fd.append("reference", resolve(pLang.value as Lang, row.text));
  return apiJson<Stats>("/record/take", { method: "POST", body: fd });
});
onSaved = () => void loadStatus();

async function loadPrompts(): Promise<void> {
  try {
    pList = await getPrompts(pLang.value as Lang);
    pIdx = Math.min(pIdx, pList.length - 1);
    $("conn").textContent = "";
    await loadStatus();
  } catch (e) {
    $("conn").textContent = ` Server error: ${e instanceof Error ? e.message : e} (check the token)`;
    $("conn").style.color = "red";
  }
  renderPrompt();
}
async function loadStatus(): Promise<void> {
  try {
    const j = await apiJson<{ saved: { id: string; duration_s: number | null }[] }>(`/record/status?lang=${pLang.value}&condition=${pCond.value}`);
    saved = new Map(j.saved.map((s) => [String(parseInt(s.id, 10)), s.duration_s]));
  } catch { saved = new Map(); }
  renderPrompt();
}
function renderPrompt(): void {
  const lang = pLang.value as Lang;
  $("p-instr").firstElementChild!.textContent = instr[pCond.value] ?? "";
  const row = pList[pIdx];
  $("p-n").textContent = row ? `${pIdx + 1}/${pList.length}` : "";
  const txt = $("p-text");
  txt.lang = lang;
  txt.textContent = row ? resolve(lang, row.text) : "(no prompts loaded)";
  const unresolved = row && /\{(PERSON|MEDICINE)\}/.test(txt.textContent ?? "");
  $("p-state").textContent = unresolved ? "Fill in the personal vocabulary above first."
    : row && saved.has(pid(row)) ? "already saved on server (recording again overwrites)" : "";
  $("p-list").replaceChildren(...pList.map((r, i) => {
    const b = document.createElement("button");
    const d = saved.get(pid(r));
    b.type = "button";
    b.textContent = `${i + 1}${saved.has(pid(r)) ? ` ✓${d ? " " + d + "s" : ""}` : ""}`;
    if (i === pIdx) b.style.fontWeight = "bold";
    b.onclick = () => { if (!busy()) { pIdx = i; pView.clear(); renderPrompt(); } };
    return b;
  }));
}
pLang.addEventListener("change", () => { if (busy()) return; pIdx = 0; pView.clear(); void loadPrompts(); });
pCond.addEventListener("change", () => { if (busy()) return; pView.clear(); void loadStatus(); });
$("p-prev").addEventListener("click", () => step(-1));
$("p-next").addEventListener("click", () => step(1));
function step(d: number): void {
  if (busy() || !pList.length) return;
  pIdx = (pIdx + d + pList.length) % pList.length;
  pView.clear(); renderPrompt();
}

let autoStop: number | undefined;
async function toggleRecord(
  btn: HTMLElement, view: TakeView, maxS: number, withVideo: boolean, timerEl: HTMLElement | null, onDone?: () => void,
): Promise<void> {
  const idle = btn.textContent!.replace(" (Space)", "");
  const finish = async () => {
    clearTimeout(autoStop);
    const take = await mic.stop();
    btn.textContent = idle + (btn.id === "p-rec" ? " (Space)" : "");
    const s = await view.show(take);
    if (s) onDone?.();
  };
  if (mic.collecting) { await finish(); return; }
  if (!(await enableMic(withVideo))) return;
  view.clear();
  $("clip-warn").textContent = ""; $("level-hint").textContent = "";
  mic.start();
  btn.textContent = "Stop" + (btn.id === "p-rec" ? " (Space)" : "");
  const t0 = performance.now();
  const tick = window.setInterval(() => {
    if (!mic.collecting) { clearInterval(tick); return; }
    const s = (performance.now() - t0) / 1000;
    if (timerEl) timerEl.textContent = timerEl.id === "v-timer" ? s.toFixed(1) : `${s.toFixed(1)} s`;
    if (timerEl?.id === "v-timer") $("v-warn").textContent = s < 30 ? "keep going: at least 30 s is best" : "good length";
  }, 100);
  autoStop = window.setTimeout(() => void finish(), maxS * 1000);
}
const pRecord = () => {
  if (!pList[pIdx]) return;
  void toggleRecord($("p-rec"), pView, 30, false, null, () => void loadStatus());
};
$("p-rec").addEventListener("click", pRecord);
$("p-rerec").addEventListener("click", () => { if (!busy()) pRecord(); });

// ------------------------------------------------------------------ voice reference mode
const vView = new TakeView($("v-take"), async (t) => {
  const fd = new FormData();
  fd.append("audio", t.wav, "voice_ref.wav");
  fd.append("lang", $<HTMLSelectElement>("v-lang").value);
  fd.append("transcript", $<HTMLTextAreaElement>("v-transcript").value);
  return apiJson<Stats>("/record/voice_ref", { method: "POST", body: fd });
});
$("v-rec").addEventListener("click", () => void toggleRecord($("v-rec"), vView, 60, false, $("v-timer")));

// ------------------------------------------------------------------ video mode
const mLang = $<HTMLSelectElement>("m-lang"), mCond = $<HTMLSelectElement>("m-cond"), mPrompt = $<HTMLSelectElement>("m-prompt");
async function loadVideoPrompts(): Promise<void> {
  try {
    const l = mLang.value as Lang;
    const rows = await getPrompts(l);
    mPrompt.replaceChildren(new Option("free (no prompt)", ""), ...rows.map((r) => new Option(`${parseInt(r.id, 10)}. ${resolve(l, r.text)}`, r.id)));
  } catch { /* token missing: shown in the header */ }
  showVideoText();
}
const videoRow = (): PromptRow | undefined => promptCache[mLang.value as Lang]?.find((r) => r.id === mPrompt.value);
function showVideoText(): void {
  const r = videoRow();
  const el = $("m-text");
  el.lang = mLang.value;
  el.textContent = r ? resolve(mLang.value as Lang, r.text) : "";
}
mLang.addEventListener("change", () => void loadVideoPrompts());
mPrompt.addEventListener("change", showVideoText);
const mView = new TakeView($("m-take"), async (t) => {
  const r = videoRow();
  const fd = new FormData();
  const ext = (t.video?.type ?? "").includes("mp4") ? "mp4" : "webm";
  fd.append("video", t.video!, `take.${ext}`);
  fd.append("audio", t.wav, "take.wav");
  fd.append("lang", mLang.value); fd.append("condition", mCond.value);
  if (r) { fd.append("prompt_id", pid(r)); fd.append("reference", resolve(mLang.value as Lang, r.text)); }
  else fd.append("reference", $<HTMLInputElement>("m-ref").value);
  return apiJson<Stats>("/record/video", { method: "POST", body: fd });
});
$("m-rec").addEventListener("click", () => void toggleRecord($("m-rec"), mView, videoRow() ? 30 : 120, true, $("m-timer")));

// ------------------------------------------------------------------ keyboard
// Buttons are blurred after a click so Space/Enter shortcuts keep working.
document.addEventListener("click", (e) => { const t = e.target as HTMLElement; if (t.tagName === "BUTTON") t.blur(); });
document.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes((e.target as HTMLElement).tagName)) return;
  if (mode !== "prompts" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === " ") { e.preventDefault(); pRecord(); }
  else if (e.key === "Enter") { e.preventDefault(); step(1); }
  else if (e.key === "r" || e.key === "R") { if (!busy()) pRecord(); }
  else if (e.key === "ArrowRight") step(1);
  else if (e.key === "ArrowLeft") step(-1);
});

// ------------------------------------------------------------------ init
async function refreshAll(): Promise<void> {
  (Object.keys(promptCache) as Lang[]).forEach((k) => delete promptCache[k]);
  await loadPrompts();
}
buildVocabUi();
setMode("prompts");
void refreshAll();
