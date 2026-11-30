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
  hi: "नमस्ते, यह Ankahi में मेरी आवाज़ है।",
  en: "Hello, this is my voice in Ankahi.",
  ta: "வணக்கம், இது அன்கஹியில் என் குரல்.",
};

export const REF_SR = 24000;
const MAX_TAKE_S = 15;
const GAP_S = 0.3;
export const MIN_TOTAL_S = 10;
export const MAX_TOTAL_S = 30;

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

  get complete(): boolean { return this.takes.length > 0 && this.takes.every(Boolean); }

  get started(): boolean { return this.takes.some(Boolean); }

  transcript(): string { return this.prompts.join(" "); }

  wav(): Blob {
    return encodeWav(joinTakes(this.takes.map((t) => (t as Take).pcm), REF_SR), REF_SR);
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
        const ctx = new AudioContext({ sampleRate: REF_SR });
        const dec = await ctx.decodeAudioData(await blob.arrayBuffer());
        ctx.close().catch(() => { /* ignore */ });
        const pcm = dec.getChannelData(0).slice();
        const old = this.takes[i];
        if (old) URL.revokeObjectURL(old.url);
        this.takes[i] = { pcm, seconds: pcm.length / REF_SR, url: URL.createObjectURL(encodeWav(pcm, REF_SR)) };
      } catch {
        this.takes[i] = null;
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
    const s = document.getElementById("voice-status");
    if (s) s.textContent = msg;
  }
}
