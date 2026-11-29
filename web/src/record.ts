// Guided, automatic recording session. Plain page, no styling work.
// Audio: lossless PCM via AudioWorklet -> 16-bit WAV. Video: MediaRecorder, only during a take.

import { PRIMARY_BASE, TOKEN_KEY } from "./api";
import { Endpointer, estimateFloor, trimRange, FLOOR_WINDOW_S, MAX_TAKE_S } from "./endpoint";
import { FramingGuide } from "./framing";

interface PlanTake { lang: string; condition: string; prompt_id: string; text: string; roman: string; meaning: string }
interface Para { lang: string; roman: string; text: string; meaning: string }
interface Plan { takes: PlanTake[]; paragraphs: Para[] }
interface Job {
  key: string; label: string; kind: "take" | "voice";
  wav: Blob; video?: Blob; fields: Record<string, string>;
  url?: string; // personalise / phrase bank: one request with audio + video; absent = the original two-step eval upload
}
type Mode = "all" | "personal" | "personal_hi" | "phrase" | "eval";
/** One take of any session type. `fields` go to the server verbatim (reference = Devanagari/English, never the Roman display form). */
interface Item { key: string; lang: string; instr: string; sentence: string; meaning: string; fields: Record<string, string>; url?: string }
interface PersonalTake { n: number; lang: string; text: string; roman: string; meaning: string; sentence_id: string }
interface PhraseTake { phrase_id: string; style: string; take: number; lang: string; text: string; roman: string; meaning: string }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const BASE = PRIMARY_BASE;
const DEV_KEY = "ankahi.recdev";
const delay = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
let currentScreen = "check";
const show = (id: string) => {
  currentScreen = id;
  ["check", "welcome", "takes", "voice", "end"].forEach((s) => ($(s).hidden = s !== id));
  syncCam();
};
function syncCam(): void {
  const wrap = $("camwrap");
  wrap.hidden = !(camOn && ["check", "welcome", "takes"].includes(currentScreen));
  wrap.classList.toggle("small", currentScreen === "takes");
}

// ------------------------------------------------------------------ api
const auth = (): Record<string, string> => {
  const t = (localStorage.getItem(TOKEN_KEY) ?? "").trim();
  return t ? { Authorization: `Bearer ${t}` } : {};
};
async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + "/api/v1" + path, { ...init, headers: { ...auth(), ...(init?.headers ?? {}) } });
  if (!res.ok) throw new Error(`${res.status}`);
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

const VIDEO_TYPES = ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"];

class Mic {
  stream: MediaStream | null = null;
  ctx: AudioContext | null = null;
  hasVideo = false;
  recording = false;
  private ring: Float32Array[] = [];
  private ringRms: number[] = [];
  private ringSamples = 0;
  private chunks: Float32Array[] = [];
  private rec: MediaRecorder | null = null;
  private vchunks: Blob[] = [];
  onFrame: (rms: number, dt: number) => void = () => {};

  get sr(): number { return this.ctx?.sampleRate ?? 48000; }
  get live(): boolean { return !!this.stream && this.stream.getAudioTracks().some((t) => t.readyState === "live"); }

  async open(video: boolean): Promise<void> {
    this.close();
    const dev = localStorage.getItem(DEV_KEY) ?? "";
    const audio: MediaTrackConstraints = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 };
    const audios: MediaTrackConstraints[] = dev ? [{ ...audio, deviceId: { exact: dev } }, audio] : [audio];
    let err: unknown;
    for (const a of audios) {
      try { this.stream = await navigator.mediaDevices.getUserMedia({ audio: a, video }); err = null; break; }
      catch (e) { err = e; }
    }
    if (!this.stream) throw err;
    this.hasVideo = video;
    const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.ctx = new AC(); // native rate; the server resamples
    await this.ctx.resume().catch(() => {});
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await this.ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const src = this.ctx.createMediaStreamSource(new MediaStream(this.stream.getAudioTracks()));
    // One output routed through a muted gain to the destination: a node with no path to the
    // destination may never be pulled (no frames at all, so a flat level bar).
    const node = new AudioWorkletNode(this.ctx, "cap", { numberOfInputs: 1, numberOfOutputs: 1 });
    node.port.onmessage = (ev: MessageEvent<Float32Array>) => this.onChunk(ev.data);
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    src.connect(node);
    node.connect(mute).connect(this.ctx.destination);
    this.framesSeen = 0;
  }

  framesSeen = 0;

  /** Chrome keeps an AudioContext suspended until a user gesture: call from click handlers. */
  async wake(): Promise<void> {
    if (this.ctx && this.ctx.state !== "running") await this.ctx.resume().catch(() => {});
  }

  private onChunk(d: Float32Array): void {
    this.framesSeen++;
    let sum = 0;
    for (let i = 0; i < d.length; i++) sum += d[i] * d[i];
    const rms = Math.sqrt(sum / d.length);
    if (this.recording) this.chunks.push(d);
    else {
      this.ring.push(d); this.ringRms.push(rms); this.ringSamples += d.length;
      while (this.ring.length > 1 && this.ringSamples - this.ring[0].length >= this.sr * 1.0) {
        this.ringSamples -= this.ring.shift()!.length; this.ringRms.shift();
      }
    }
    this.onFrame(rms, d.length / this.sr);
  }

  /** RMS values of the most recent frames (idle buffer) covering about `s` seconds. */
  recentRms(s: number): number[] {
    const n = Math.max(1, Math.round((s * this.sr) / 2048));
    return this.ringRms.slice(-n);
  }

  settings(): MediaTrackSettings | null { return this.stream?.getAudioTracks()[0]?.getSettings() ?? null; }

  /** Starts a take; returns the pre-roll length (seconds) already in the buffer. */
  begin(withVideo: boolean): number {
    this.chunks = this.ring; this.ring = []; this.ringRms = [];
    const pre = this.ringSamples / this.sr;
    this.ringSamples = 0;
    this.vchunks = [];
    this.recording = true;
    if (withVideo && this.hasVideo && this.stream) {
      try {
        const mime = VIDEO_TYPES.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
        this.rec = new MediaRecorder(this.stream, mime ? { mimeType: mime } : undefined);
        this.rec.ondataavailable = (e) => { if (e.data.size) this.vchunks.push(e.data); };
        this.rec.start(1000);
      } catch { this.rec = null; }
    }
    return pre;
  }

  async finish(): Promise<{ pcm: Float32Array; video?: Blob }> {
    this.recording = false;
    let video: Blob | undefined;
    if (this.rec) {
      const r = this.rec;
      await new Promise<void>((res) => { r.onstop = () => res(); r.stop(); });
      if (this.vchunks.length) video = new Blob(this.vchunks, { type: r.mimeType || "video/webm" });
      this.rec = null;
    }
    const n = this.chunks.reduce((a, c) => a + c.length, 0);
    const pcm = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) { pcm.set(c, o); o += c.length; }
    this.chunks = [];
    return { pcm, video };
  }

  close(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.stream = null; this.ctx = null; this.recording = false;
    this.ring = []; this.ringRms = []; this.ringSamples = 0;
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

// ------------------------------------------------------------------ level bar + take hooks
const bars = ["level", "level2", "level3"].map((i) => $(i));
let testPeak = 0;
let frameHook: ((rms: number, dt: number) => void) | null = null;
mic.onFrame = (rms, dt) => {
  // Audio logic first; drawing can never be allowed to break it.
  testPeak = Math.max(testPeak, rms);
  frameHook?.(rms, dt);
  const db = rms > 1e-6 ? 20 * Math.log10(rms) : -120;
  const w = `${Math.round(Math.max(0, Math.min(1, (db + 70) / 60)) * 100)}%`;
  for (const b of bars) if (b) b.style.width = w; // the ids are on the fill elements themselves
};

// ------------------------------------------------------------------ upload queue (background, with retries)
const queue: Job[] = [];
const failed: Job[] = [];
const savedKeys = new Set<string>();
let working = false;

async function send(j: Job): Promise<void> {
  const fd = new FormData();
  fd.append("audio", j.wav, "take.wav");
  for (const [k, v] of Object.entries(j.fields)) fd.append(k, v);
  if (j.url) {
    if (j.video) fd.append("video", j.video, `take.${j.video.type.includes("mp4") ? "mp4" : "webm"}`);
    await apiJson(j.url, { method: "POST", body: fd });
    return;
  }
  await apiJson(j.kind === "take" ? "/record/take" : "/record/voice_ref", { method: "POST", body: fd });
  if (j.kind === "take" && j.video) {
    const vf = new FormData();
    const ext = j.video.type.includes("mp4") ? "mp4" : "webm";
    vf.append("video", j.video, `take.${ext}`);
    for (const k of ["lang", "condition", "prompt_id", "reference"]) vf.append(k, j.fields[k]);
    await apiJson("/record/video", { method: "POST", body: vf });
  }
}
async function pump(): Promise<void> {
  if (working) return;
  working = true;
  renderSave();
  let j: Job | undefined;
  while ((j = queue.shift())) {
    let ok = false;
    for (let a = 0; a < 3 && !ok; a++) {
      try { await send(j); ok = true; } catch { await delay(1000 * 2 ** a); }
    }
    if (ok) savedKeys.add(j.key);
    else if (!queue.some((q) => q.key === j!.key)) failed.push(j);
    renderSave();
  }
  working = false;
  renderSave();
}
function enqueue(j: Job): void {
  const dedupe = (a: Job[]) => { const i = a.findIndex((x) => x.key === j.key); if (i >= 0) a.splice(i, 1); };
  dedupe(queue); dedupe(failed);
  queue.push(j);
  void pump();
}
function renderSave(): void {
  const txt = queue.length || working ? "saving…" : failed.length ? "" : "all saved";
  $("save-state").textContent = txt;
  $("end-state").textContent = txt === "saving…" ? "Still saving… please keep this page open." : failed.length ? "" : "Everything is saved.";
  for (const id of ["failed", "v-failed", "end-failed"]) {
    $(id).replaceChildren(...failed.map((j) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = `Couldn't save ${j.label}: tap to retry`;
      b.onclick = () => enqueue(j);
      return b;
    }));
  }
  const n = (p: string) => [...savedKeys].filter((k) => k.startsWith(p)).length;
  $("end-count").textContent = `${n("t:") + n("p:") + n("b:")} takes and ${n("v:")} voice paragraphs saved.`;
}

// ------------------------------------------------------------------ check screen
let tokenOk = false;
let camOn = false;
let camTried = false;
const guide = new FramingGuide($<HTMLVideoElement>("preview"), $<HTMLCanvasElement>("framing"));
guide.onChange = (s, msg) => {
  const m = $("frame-msg");
  m.textContent = msg;
  m.className = s === "ok" ? "ok" : "";
};
const tokenEl = $<HTMLInputElement>("token");
tokenEl.value = localStorage.getItem(TOKEN_KEY) ?? "";

function updateStart(): void { $<HTMLButtonElement>("start").disabled = !(tokenOk && mic.live); }
async function checkToken(): Promise<void> {
  localStorage.setItem(TOKEN_KEY, tokenEl.value.trim());
  try { await apiJson("/record/status?lang=en&condition=normal"); tokenOk = true; $("token-state").textContent = "✓"; }
  catch (e) {
    tokenOk = false;
    const locked = String(e instanceof Error ? e.message : e).includes("429");
    $("token-state").textContent = locked ? "Too many wrong tries: wait 15 minutes" : tokenEl.value.trim() ? "Wrong PIN" : "";
  }
  updateStart();
}
// Check only once the PIN looks complete: every wrong attempt counts toward the server's lockout.
tokenEl.addEventListener("input", () => { if (tokenEl.value.trim().length >= 4) void checkToken(); });

async function refreshDevices(): Promise<void> {
  const sel = $<HTMLSelectElement>("device");
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  const cur = mic.settings()?.deviceId ?? "";
  sel.replaceChildren(...devs.map((d, i) => {
    const o = document.createElement("option");
    o.value = d.deviceId; o.textContent = d.label || `Microphone ${i + 1}`; o.selected = d.deviceId === cur;
    return o;
  }));
}
function checkProcessing(): void {
  const s = mic.settings();
  const on = !!s && (["echoCancellation", "noiseSuppression", "autoGainControl"] as const).some((k) => s[k] === true || s[k] === undefined);
  const w = $("proc-warn");
  w.hidden = !on;
  w.textContent = on ? "Your browser is changing the sound. Please use Google Chrome." : "";
}
async function openMic(video: boolean): Promise<void> {
  $("mic-note").textContent = "";
  try {
    try { await mic.open(video); camOn = video; }
    catch (e) {
      if (!video) throw e;
      await mic.open(false); camOn = false;
      $("cam-note").textContent = "Camera isn't available, so we'll record sound only.";
    }
    if (camOn) {
      $("cam-note").textContent = "";
      const pv = $<HTMLVideoElement>("preview");
      pv.srcObject = mic.stream; void pv.play();
      void guide.start();
    } else guide.stop();
    syncCam();
    await refreshDevices();
    checkProcessing();
  } catch {
    $("mic-note").textContent = "We can't use the microphone. Please click Allow when Chrome asks, then reload this page.";
  }
  updateStart();
}
$("cam").addEventListener("click", () => { camTried = true; void openMic(true).then(() => mic.wake()); });
for (const ev of ["pointerdown", "keydown"]) document.addEventListener(ev, () => void mic.wake(), { capture: true });
$<HTMLSelectElement>("device").addEventListener("change", (e) => {
  localStorage.setItem(DEV_KEY, (e.target as HTMLSelectElement).value);
  void openMic(camOn);
});
$("test").addEventListener("click", async () => {
  const q = $("quiet");
  await mic.wake();
  q.textContent = "Listening... whisper something now";
  q.className = "";
  const floor = Math.max(1e-5, Math.min(...(mic.recentRms(0.5).length ? mic.recentRms(0.5) : [1e-5])));
  const seenBefore = mic.framesSeen;
  testPeak = 0;
  await delay(3500);
  if (mic.framesSeen === seenBefore) {
    q.textContent = "No sound is reaching the page. Pick your mic again in the list above, or reload the page.";
    q.className = "warn";
  } else if (testPeak < 0.0015 && testPeak < floor * 3) {
    q.textContent = "Very quiet: move the mic a bit closer (you can still start).";
    q.className = "warn";
  } else { q.textContent = "Sounds good ✓"; q.className = ""; }
});

// ------------------------------------------------------------------ session
let plan: Plan = { takes: [], paragraphs: [] };
let mode: Mode = "all";
let items: Item[] = [];
const durs = new Map<string, number>(); // key -> seconds of speech recorded (personalise progress)
let paused = false;
let abort = false;
let redoReq = false;
let phase: "take" | "gotit" | "idle" = "idle";
let idx = 0;
let voiceMode = false;

async function sleep(ms: number): Promise<boolean> {
  const end = performance.now() + ms;
  while (performance.now() < end) { if (abort) return false; await delay(50); }
  return !abort;
}
const setStatus = (t: string) => ($("t-status").textContent = t);
const INSTR: Record<string, string> = {
  normal: "Say this out loud:",
  whisper: "Now WHISPER it:",
  slurred: "Now say it SLURRED: lazy tongue, barely move your jaw, a bit quiet:",
};
const MUMBLE = "Say it the way it comes out when you're tired: lazy tongue, barely move your jaw, quieter:";
const MUMBLE_SAY = "Say this MUMBLED";
const MUMBLE_LIPS = "Say this MUMBLED, but move your lips";
const keyOf = (t: PlanTake) => `t:${t.lang}/${t.condition}/${parseInt(t.prompt_id, 10)}`;

// ---- setup fields (stored here, sent with each take)
const SETUP_KEY = "ankahi.setup", SESSION_KEY = "ankahi.session3";
interface Setup { name: string; family: string; mix: string }
function loadSetup(): Setup {
  try { return { name: "Dhruv Mathur", family: "", mix: "Hindi + English", ...JSON.parse(localStorage.getItem(SETUP_KEY) ?? "{}") }; }
  catch { return { name: "Dhruv Mathur", family: "", mix: "Hindi + English" }; }
}
function readSetup(): Setup {
  const s = { name: $<HTMLInputElement>("s-name").value.trim(), family: $<HTMLInputElement>("s-family").value.trim(), mix: $<HTMLInputElement>("s-mix").value.trim() };
  localStorage.setItem(SETUP_KEY, JSON.stringify(s));
  return s;
}
{
  const s = loadSetup();
  $<HTMLInputElement>("s-name").value = s.name;
  $<HTMLInputElement>("s-family").value = s.family;
  $<HTMLInputElement>("s-mix").value = s.mix;
}
const DESC: Record<Mode, string> = {
  all: "150 everyday sentences, then 30 short phrases x 2 takes = 210 takes, all MUMBLED. Resumes where you left off.",
  eval: "10 Hindi + 10 English sentences, each normal, whispered and slurred, then a voice paragraph.",
  personal: "Only the 150 everyday sentences (Hindi shown in Roman letters), all mumbled.",
  personal_hi: "Hindi only: the remaining Hindi everyday sentences (shown in Roman letters), all mumbled. ~30 more gets you to ~5 min of Hindi.",
  phrase: "Default now: the 30 short phrases, each 2 times, mumbled with real lip movement.",
};
const sessionEl = $<HTMLSelectElement>("session");
sessionEl.value = localStorage.getItem(SESSION_KEY) ?? "all";
if (!sessionEl.value) sessionEl.value = "all";
function syncSession(): void {
  mode = sessionEl.value as Mode;
  localStorage.setItem(SESSION_KEY, mode);
  $("session-desc").textContent = DESC[mode];
  $("setup").hidden = mode === "eval";
  $<HTMLButtonElement>("start").textContent = mode === "eval" ? "Start session" : mode === "all" ? "Start recording (210 takes)" : mode === "personal" || mode === "personal_hi" ? "Start Personalise" : "Start Phrase bank";
}
sessionEl.addEventListener("change", syncSession);
syncSession();

const minutesDone = () => [...durs.values()].reduce((a, b) => a + b, 0) / 60;
function renderTake(): void {
  const t = items[idx];
  const n = items.length;
  $("progress").textContent = `Take ${idx + 1} of ${n}`;
  $("minutes").textContent = mode === "eval" ? "" : `${minutesDone().toFixed(1)} min of speech recorded so far`;
  $("t-instr").textContent = t.instr;
  $("t-sentence").textContent = t.sentence;
  $("t-meaning").textContent = t.meaning;
}

/** Hold the countdown until the face is found and the mouth is in frame (or the user taps Record anyway). */
async function waitFraming(): Promise<boolean> {
  if (mode === "eval" || !camOn || !guide.available) return true;
  const btn = $<HTMLButtonElement>("anyway");
  let skip = false;
  btn.hidden = false;
  btn.onclick = () => { skip = true; };
  try {
    while (!guide.ok && !skip) {
      if (abort) return false;
      setStatus(guide.available ? guide.message : "");
      await delay(100);
      if (!guide.available) break;
    }
  } finally { btn.hidden = true; }
  return !abort;
}

type TakeResult = "ok" | "saved_unsure" | "abort" | "silent" | "nosound";
let missesOnTake = 0; // consecutive "didn't catch that" on the current take
async function recordOne(t: Item): Promise<TakeResult> {
  phase = "take";
  if (!(await waitFraming())) return "abort";
  for (const n of [3, 2, 1]) {
    setStatus(String(n));
    if (!(await sleep(1000))) return "abort";
  }
  const floor = estimateFloor(mic.recentRms(FLOOR_WINDOW_S));
  const ep = new Endpointer(floor);
  let peak = 0;
  const framesAtStart = mic.framesSeen;
  let done: () => void = () => {};
  const finished = new Promise<void>((res) => { done = res; });
  frameHook = (rms, dt) => {
    if (!mic.recording) return;
    peak = Math.max(peak, rms);
    const s = ep.push(rms, dt);
    if (s === "done" || s === "timeout") done();
  };
  guide.beginTake();
  const pre = mic.begin(true);
  setStatus("● Speak now");
  const guard = window.setInterval(() => { if (abort) done(); }, 50);
  const stall = window.setTimeout(done, 10000);
  await finished;
  clearInterval(guard); clearTimeout(stall);
  frameHook = null;
  const { pcm, video } = await mic.finish();
  const face = guide.endTake();
  if (abort) return "abort";
  if (mic.framesSeen === framesAtStart) return "nosound";
  const fields: Record<string, string> = { ...t.fields };
  if (t.url && face !== null) fields.face_ratio = String(face);
  const job = (wav: Blob): Job => ({ key: t.key, label: `take ${idx + 1}`, kind: "take", wav, video, fields, url: t.url });
  if (ep.state !== "done") {
    // Never trap the user in a retry loop: if there was some sound, or this is the second miss,
    // keep the whole take (<= 8.5 s) and let them use "Redo last" if it was wrong.
    if (peak > floor * 1.5 || missesOnTake >= 1) {
      missesOnTake = 0;
      const n = Math.min(pcm.length, Math.round(mic.sr * (MAX_TAKE_S + 0.5)));
      durs.set(t.key, n / mic.sr);
      enqueue(job(encodeWav(pcm.slice(0, n), mic.sr)));
      return "saved_unsure";
    }
    missesOnTake++;
    return "silent";
  }
  missesOnTake = 0;
  const [a, b] = trimRange(ep, pre, pcm.length, mic.sr);
  durs.set(t.key, (b - a) / mic.sr);
  enqueue(job(encodeWav(pcm.slice(a, b), mic.sr)));
  return "ok";
}

async function runTakes(): Promise<void> {
  while (idx < items.length) {
    if (redoReq) {
      redoReq = false;
      if (phase !== "take") idx = Math.max(0, idx - 1);
    }
    abort = false;
    while (paused) { await delay(100); if (redoReq) { redoReq = false; idx = Math.max(0, idx - 1); } }
    abort = false;
    renderTake();
    const r = await recordOne(items[idx]);
    if (r === "ok" || r === "saved_unsure") {
      phase = "gotit";
      idx++;
      setStatus(r === "ok" ? "Got it ✓" : "Saved ✓ (if that wasn't right, press Redo last)");
      await sleep(r === "ok" ? 800 : 1800);
    } else if (r === "nosound") {
      setStatus("No sound is reaching the page. Pick your mic again on the check screen, then press Resume.");
      setPaused(true);
    } else if (r === "silent") {
      setStatus("Didn't catch that, let's try again");
      phase = "idle";
      await sleep(1500);
    } else if (paused) setStatus("Paused");
  }
  phase = "idle";
  if (mode === "eval") void runVoice();
  else {
    mic.close();
    guide.stop();
    camOn = false;
    show("end");
    renderSave();
  }
}

function setPaused(p: boolean): void {
  paused = p;
  $("pause").textContent = p ? "Resume" : "Pause";
  if (p) { abort = true; setStatus("Paused"); }
}
$("pause").addEventListener("click", () => { if (!voiceMode) setPaused(!paused); });
$("redo").addEventListener("click", () => { if (voiceMode) return; redoReq = true; abort = true; if (paused) setPaused(false); });
document.addEventListener("click", (e) => { const t = e.target as HTMLElement; if (t.tagName === "BUTTON") t.blur(); });
document.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes((e.target as HTMLElement).tagName)) return;
  if ($("takes").hidden || voiceMode) return;
  if (e.key === " ") { e.preventDefault(); setPaused(!paused); }
  else if (e.key === "Backspace") { e.preventDefault(); $("redo").click(); }
});

// ------------------------------------------------------------------ voice sample step
async function runVoice(): Promise<void> {
  voiceMode = true;
  show("voice");
  for (const p of plan.paragraphs) {
    $("v-sentence").textContent = p.roman;
    $("v-meaning").textContent = p.meaning;
    const start = $<HTMLButtonElement>("v-start"), doneBtn = $<HTMLButtonElement>("v-done");
    let ok = false;
    $("v-status").textContent = "";
    while (!ok) {
      start.hidden = false; doneBtn.hidden = true;
      await new Promise<void>((res) => { start.onclick = () => res(); });
      start.hidden = true;
      for (const n of [3, 2, 1]) { $("v-status").textContent = String(n); await delay(1000); }
      mic.begin(false);
      doneBtn.hidden = false;
      const t0 = performance.now();
      const stop = new Promise<void>((res) => { doneBtn.onclick = () => res(); });
      const tick = window.setInterval(() => { $("v-status").textContent = `● Reading... ${Math.round((performance.now() - t0) / 1000)} s`; }, 250);
      await Promise.race([stop, delay(45000)]);
      clearInterval(tick);
      doneBtn.hidden = true;
      const { pcm } = await mic.finish();
      if (pcm.length / mic.sr < 20) {
        $("v-status").textContent = "That was a bit short, please read the whole paragraph. Tap the button to try again.";
        start.textContent = "Record again";
        continue;
      }
      enqueue({
        key: `v:${p.lang}`, label: `the ${p.lang === "hi" ? "Hindi" : "English"} paragraph`, kind: "voice", wav: encodeWav(pcm, mic.sr),
        fields: { lang: p.lang, transcript: p.text, roman: p.roman },
      });
      $("v-status").textContent = "Got it ✓";
      start.textContent = "Start reading";
      ok = true;
      await delay(800);
    }
  }
  voiceMode = false;
  mic.close();
  show("end");
  renderSave();
}

// ------------------------------------------------------------------ start / resume
function firstMissing(): number {
  const i = items.findIndex((t) => !savedKeys.has(t.key));
  return i < 0 ? items.length : i;
}
function begin(): void {
  show("takes");
  void runTakes();
}
const evalItems = (): Item[] => plan.takes.map((t) => ({
  key: keyOf(t), lang: t.lang, instr: INSTR[t.condition], sentence: t.roman, meaning: t.meaning,
  fields: { lang: t.lang, condition: t.condition, prompt_id: String(parseInt(t.prompt_id, 10)), reference: t.text },
}));

async function loadSession(): Promise<void> {
  savedKeys.clear(); durs.clear();
  if (mode === "eval") {
    plan = await apiJson<Plan>("/record/session");
    items = evalItems();
    for (const lang of ["hi", "en"]) {
      for (const cond of ["normal", "whisper", "slurred"]) {
        const j = await apiJson<{ saved: { id: string }[] }>(`/record/status?lang=${lang}&condition=${cond}`);
        j.saved.forEach((s) => savedKeys.add(`t:${lang}/${cond}/${parseInt(s.id, 10)}`));
      }
    }
    return;
  }
  const s = readSetup();
  const q = new URLSearchParams({ name: s.name, family: s.family, mix: s.mix }).toString();
  const who = { name: s.name, family: s.family, mix: s.mix };
  items = [];
  if (mode === "all" || mode === "personal" || mode === "personal_hi") {
    const j = await apiJson<{ takes: PersonalTake[] }>(`/record/personal/session?${q}`);
    const takes = mode === "personal_hi" ? j.takes.filter((t) => t.lang === "hi") : j.takes;
    items.push(...takes.map((t) => ({
      key: `p:${t.n}`, lang: t.lang, instr: MUMBLE_SAY, sentence: t.roman, meaning: t.lang === "hi" ? t.meaning : "",
      url: "/record/personal/take",
      fields: { lang: t.lang, n: String(t.n), reference: t.text, roman: t.roman, ...who },
    })));
    const st = await apiJson<{ saved: { key: string; duration_s: number | null }[] }>("/record/personal/status");
    st.saved.forEach((x) => { savedKeys.add(x.key); durs.set(x.key, x.duration_s ?? 0); });
  }
  if (mode === "all" || mode === "phrase") {
    const j = await apiJson<{ takes: PhraseTake[] }>(`/record/phrasebank/session?${q}`);
    items.push(...j.takes.map((t) => ({
      key: `b:${t.phrase_id}/take${t.take}`, lang: t.lang, instr: MUMBLE_LIPS, sentence: t.roman, meaning: t.lang === "hi" ? t.meaning : "",
      url: "/record/phrasebank/take",
      fields: { lang: t.lang, phrase_id: t.phrase_id, take: String(t.take), style: "mumbled", reference: t.text, roman: t.roman, ...who },
    })));
    const st = await apiJson<{ saved: { key: string; duration_s: number | null }[] }>("/record/phrasebank/status");
    st.saved.forEach((x) => { savedKeys.add(x.key); durs.set(x.key, x.duration_s ?? 0); });
  }
}

$("start").addEventListener("click", async () => {
  const btn = $<HTMLButtonElement>("start");
  btn.disabled = true;
  try {
    await mic.ctx?.resume();
    if (!camOn && !camTried) { camTried = true; await openMic(true); }
    await loadSession();
  } catch {
    $("mic-note").textContent = "Couldn't reach the server. Check the PIN and try again.";
    updateStart();
    return;
  }
  const n = firstMissing();
  if (n === 0) { idx = 0; begin(); return; }
  $("welcome-text").textContent = n >= items.length
    ? `Welcome back: all ${items.length} takes are saved.${mode === "eval" ? " One last step to go." : ""}`
    : `Welcome back: continuing from take ${n + 1} of ${items.length}`;
  show("welcome");
  $("continue").onclick = () => { idx = n; begin(); };
  $("restart").onclick = () => { savedKeys.clear(); durs.clear(); idx = 0; begin(); };
});

// ------------------------------------------------------------------ init
void openMic(false);
void checkToken();
