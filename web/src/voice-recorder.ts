// In-page reference recording for voice cloning: the person reads a few short sentences aloud, one at a time,
// instead of uploading a file. The takes are joined (with short pauses) into one WAV and the sentences become the
// transcript. Raw capture: no echo cancellation / noise suppression / auto gain (they colour the voice).

export type PromptLang = "hi" | "en";

// From eval/voice_paragraphs.json (phonetically varied everyday sentences); ~20 s read at a normal pace.
export const PROMPTS: Record<PromptLang, string[]> = {
  hi: [
    "नमस्ते। आज मौसम बहुत सुहाना है।",
    "हम सुबह जल्दी उठे, चाय पी और थोड़ी देर अख़बार पढ़ा।",
    "शाम को हम सब बाज़ार जाएँगे और वहाँ से फल, सब्ज़ियाँ और एक नई किताब लाएँगे।",
    "रात को घर पर सब साथ बैठकर खाना खाएँगे, गाने सुनेंगे और पुरानी यादों के बारे में बात करेंगे।",
  ],
  en: [
    "Hello. Today the weather is lovely, so we started the morning early with a cup of tea and the newspaper.",
    "In the evening we're planning to walk to the market to buy some fruit, fresh vegetables and a new book.",
    "After that, everyone will sit together at home for dinner, listen to some old songs and talk about the people and places we miss.",
    "Days like this are my favourite, because they are simple and calm.",
  ],
};

export const SAMPLE_SENTENCE: Record<string, string> = {
  hi: "नमस्ते, यह अनकही में मेरी आवाज़ है।",
  en: "Hello, this is my voice in Ankahi.",
  ta: "வணக்கம், இது அன்கஹியில் என் குரல்.",
};

export const REF_SR = 24000;
const MAX_TAKE_S = 15;
const GAP_S = 0.3;
export const MIN_TOTAL_S = 8;   // backend needs >= 6 s of speech after trimming; keep a margin
export const MAX_TOTAL_S = 28;  // backend accepts <= 30 s; longer recordings use the first sentences that fit
const TRIM_PAD_S = 0.15;

type Take = { pcm: Float32Array; seconds: number; url: string };

function encodeWav(x: Float32Array, sr: number): Blob {
  const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
  const w = (o: number, t: string) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

/** Cut leading/trailing silence (frames below 4 % of the peak RMS, floor 0.003), keeping a short pad. */
export function trimSilence(x: Float32Array, sr: number, padS = TRIM_PAD_S): Float32Array {
  const fl = Math.max(1, Math.round(0.02 * sr));
  const n = Math.floor(x.length / fl);
  if (n < 2) return x;
  const rms = new Float32Array(n);
  let peak = 0;
  for (let f = 0; f < n; f++) {
    let e = 0;
    for (let i = f * fl; i < (f + 1) * fl; i++) e += x[i] * x[i];
    rms[f] = Math.sqrt(e / fl);
    if (rms[f] > peak) peak = rms[f];
  }
  const th = Math.max(0.003, 0.04 * peak);
  let a = 0, b = n - 1;
  while (a < n && rms[a] < th) a++;
  while (b > a && rms[b] < th) b--;
  if (a >= n) return x.slice(0, 0);
  const pad = Math.round(padS * sr);
  return x.slice(Math.max(0, a * fl - pad), Math.min(x.length, (b + 1) * fl + pad));
}

/** Linear resampling (only used when the browser cannot decode at REF_SR directly). */
export function resample(x: Float32Array, from: number, to: number): Float32Array {
  if (from === to) return x;
  const n = Math.round(x.length * to / from), out = new Float32Array(n), r = from / to;
  for (let i = 0; i < n; i++) {
    const p = i * r, j = Math.floor(p), f = p - j;
    out[i] = (x[j] ?? 0) * (1 - f) + (x[j + 1] ?? x[j] ?? 0) * f;
  }
  return out;
}

/** Which recorded takes to use: in order, as many whole sentences as fit under maxS. */
export function selectTakes(seconds: (number | null)[], maxS = MAX_TOTAL_S, gapS = GAP_S): { idx: number[]; total: number } {
  const idx: number[] = [];
  let total = 0;
  seconds.forEach((s, i) => {
    if (s == null) return;
    const add = s + (idx.length ? gapS : 0);
    if (total + add <= maxS) { idx.push(i); total += add; }
  });
  return { idx, total };
}

/** Join takes with short pauses; pure so it can be unit-tested. */
export function joinTakes(takes: Float32Array[], sr: number, gapS = GAP_S): Float32Array {
  const gap = Math.round(gapS * sr);
  const n = takes.reduce((a, t) => a + t.length, 0) + gap * Math.max(0, takes.length - 1);
  const out = new Float32Array(n);
  let o = 0;
  takes.forEach((t, i) => { out.set(t, o); o += t.length + (i < takes.length - 1 ? gap : 0); });
  return out;
}

function pickMime(): string {
  for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

export class RefRecorder {
  private takes: (Take | null)[] = [];
  private active = -1;
  private rec: MediaRecorder | null = null;
  private stopTimer = 0;
  lang: PromptLang = "en";

  private root: HTMLElement;
  private onChange: () => void;

  constructor(root: HTMLElement, onChange: () => void) {
    this.root = root;
    this.onChange = onChange;
  }

  get prompts(): string[] { return PROMPTS[this.lang]; }

  setLang(lang: string): void {
    const l: PromptLang = lang === "hi" ? "hi" : "en";
    if (l === this.lang && this.takes.length) return;
    if (this.takes.some(Boolean) && l !== this.lang) return;  // never discard recorded takes silently
    this.lang = l;
    this.reset();
  }

  reset(): void {
    this.takes.forEach((t) => t && URL.revokeObjectURL(t.url));
    this.takes = this.prompts.map(() => null);
    this.render();
    this.onChange();
  }

  get totalSeconds(): number {
    return this.takes.reduce((a, t) => a + (t ? t.seconds : 0), 0) + GAP_S * Math.max(0, this.takes.filter(Boolean).length - 1);
  }

  /** The takes that will be sent (whole sentences, in order, within MAX_TOTAL_S). */
  get selection(): { idx: number[]; total: number } { return selectTakes(this.takes.map((t) => (t ? t.seconds : null))); }

  get ready(): boolean { return this.selection.total >= MIN_TOTAL_S; }

  get complete(): boolean { return this.takes.length > 0 && this.takes.every(Boolean); }

  get started(): boolean { return this.takes.some(Boolean); }

  transcript(): string { return this.selection.idx.map((i) => this.prompts[i]).join(" "); }

  wav(): Blob {
    return encodeWav(joinTakes(this.selection.idx.map((i) => (this.takes[i] as Take).pcm), REF_SR), REF_SR);
  }

  private async start(i: number): Promise<void> {
    if (this.rec) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const mime = pickMime();
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      window.clearTimeout(this.stopTimer);
      const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      try {
        let ctx: AudioContext;
        try { ctx = new AudioContext({ sampleRate: REF_SR }); } catch { ctx = new AudioContext(); }
        const dec = await ctx.decodeAudioData(await blob.arrayBuffer());
        ctx.close().catch(() => { /* ignore */ });
        const pcm = trimSilence(resample(dec.getChannelData(0).slice(), dec.sampleRate, REF_SR), REF_SR);
        const old = this.takes[i];
        if (old) URL.revokeObjectURL(old.url);
        if (pcm.length < 0.5 * REF_SR) {
          this.takes[i] = null;
          this.status("We didn't hear anything in that take. Check the microphone, then record the sentence again.");
        } else {
          this.takes[i] = { pcm, seconds: pcm.length / REF_SR, url: URL.createObjectURL(encodeWav(pcm, REF_SR)) };
        }
      } catch (e) {
        this.takes[i] = null;
        this.status(`Could not read that recording (${e}). Please try again, or upload a recording instead.`);
      }
      this.rec = null;
      this.active = -1;
      this.render();
      this.onChange();
    };
    rec.start(250);
    this.rec = rec;
    this.active = i;
    this.stopTimer = window.setTimeout(() => this.stop(), MAX_TAKE_S * 1000);
    this.render();
  }

  private stop(): void {
    if (this.rec && this.rec.state !== "inactive") this.rec.stop();
  }

  render(): void {
    this.root.replaceChildren(...this.prompts.map((text, i) => {
      const row = document.createElement("div");
      row.className = "ref-row";
      const num = document.createElement("span");
      num.className = "ref-num";
      num.textContent = String(i + 1);
      const p = document.createElement("p");
      p.className = "ref-text";
      p.lang = this.lang;
      p.textContent = text;
      const ctl = document.createElement("div");
      ctl.className = "ref-ctl";
      const t = this.takes[i];
      const rec = document.createElement("button");
      rec.type = "button";
      rec.className = "btn" + (this.active === i ? " primary" : "");
      rec.disabled = this.active !== -1 && this.active !== i;
      rec.textContent = this.active === i ? "■ Stop" : t ? "● Record again" : "● Record";
      rec.setAttribute("aria-label", `${rec.textContent} sentence ${i + 1}`);
      rec.addEventListener("click", () => { if (this.active === i) this.stop(); else void this.start(i).catch((e) => { this.status(String(e)); }); });
      ctl.append(rec);
      const st = document.createElement("span");
      st.className = "ref-status";
      st.textContent = this.active === i ? "Recording… read the sentence, then press Stop" : t ? `✓ ${t.seconds.toFixed(1)} s` : "Not recorded yet";
      if (t && this.active !== i) {
        const a = document.createElement("audio");
        a.controls = true;
        a.src = t.url;
        a.className = "ref-audio";
        ctl.append(a);
      }
      ctl.append(st);
      row.append(num, p, ctl);
      return row;
    }));
  }

  private status(msg: string): void {
    for (const id of ["voice-status", "register-status"]) {
      const s = document.getElementById(id);
      if (s) s.textContent = msg;
    }
  }
}
